"""Time and pin the parametric storm-transposition recipe generators on the Trinity River above Dallas catalog.

The generators ``generate_sst_fixed_quota`` (annual strata, ``fixed-quota-annual``) and ``generate_sst_poisson_years``
(Poisson years) of a ``ParametricTranspositionDesign`` with the Atlas 14 72-hour GEV times the areal reduction factor
(kNN pattern pairing, ``K`` = 50 storms) are run on the study's catalog (459 storm groups, 15,991,560 pairs, the FFT
pair table from the study's cache). Each run records its wall time and its identity (the manifest fingerprint and the
event- and strata-table SHA-256), so a faster generator can be checked against the recorded identities bit for bit.

Inputs (the parametric SST study's machine-local files): ``--catalog`` the catalog blob, ``--catalog-receipt`` its
verification receipt (the fingerprints are not recomputed), ``--geometry`` the study's mask file, ``--cache`` the
folder of the prepared kernels and the pair table, ``--summary`` the rainfall run's summary (the Atlas 14 fit and its
areal reduction factor), and optionally ``--rainfall-fingerprint``, the catalog's rainfall fingerprint from an earlier
pass (the events product records it; without it the first run in a process reads every block once). ``--receipt`` is
the JSON file the results are merged into, keyed by ``--label``.

Usage::

    python verification/python/sst_parametric_recipe_benchmark.py --catalog <groups10-temperature-filled.catalog> \
        --catalog-receipt <receipt.json> --geometry <geometry.npz> --cache <depth-table-cache> \
        --summary <rainfall/summary.json> --mode annual --events 10000 --label before \
        --receipt verification/python/receipts/sst_parametric_recipe_benchmark.json
"""

from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import time
from pathlib import Path

import numpy as np

MASTER_SEED = 20261113
CRITICAL_DURATION_HOURS = 72.0
DEPTH_UNITS = "in"
BINS, MIN_AEP, MAX_AEP = 40, 1e-5, 0.99
BAND_ENDS = (0.5, 1.0)
NEIGHBOURS = 50


def load_inputs(arguments: argparse.Namespace):
    """Return the catalog, the prepared kernels, the cached FFT pair table and the Atlas 14 parent definition."""
    from pynumerics.distributions import GeneralizedExtremeValue
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.temperature import CatalogTemperature
    from stochastics.geometry import valid_placements
    from stochastics.geometry.mask import CellWeightMask
    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.prepared import cached_prepared

    receipt = json.loads(Path(arguments.catalog_receipt).read_text("utf-8"))
    summary = json.loads(Path(arguments.summary).read_text("utf-8"))
    rate = float(summary["catalog"]["operative_arrival_rate"])
    binding = next(iter(receipt["bindings"].values()))
    plain, _, _ = load_blob(arguments.catalog, mapped=True, verified_fingerprint=receipt["content_fingerprint"])
    plain = plain.with_arrival_rate(rate, "calibrated")
    temperature = CatalogTemperature.from_blob(arguments.catalog, verified_fingerprint=receipt["temperature_fingerprint"])
    catalog = temperature.attach(plain, "USCustomary").with_verified_fingerprints(
        binding["catalog_content_fingerprint"], binding["catalog_precipitation_fingerprint"],
        arguments.rainfall_fingerprint)
    data = np.load(arguments.geometry)

    def mask(key):
        return CellWeightMask(catalog.grid, data[f"{key}_cells"], data[f"{key}_weights"], float(data[f"{key}_area"][0]))

    names = [str(n) for n in data["names"]]
    watershed, domain = mask("watershed"), mask("domain")
    region = valid_placements(mask("region_watershed"), domain)
    subs = [mask(f"sub{i}") for i in range(len(names))]
    kernels, _ = cached_prepared(catalog, watershed, region, subs, Path(arguments.cache))
    table, _ = TranspositionDepthTable.cached(kernels, CRITICAL_DURATION_HOURS, Path(arguments.cache), method="fft")
    a14 = summary["fits"]["A14"]
    arf = float(a14["arf"])
    gev = GeneralizedExtremeValue(a14["fit"]["xi"] * arf, a14["fit"]["alpha"] * arf, a14["fit"]["kappa"])
    parent = RainfallParentDefinition.annual_distribution(gev, CRITICAL_DURATION_HOURS, DEPTH_UNITS)
    return catalog, kernels, table, parent, rate


def generate(arguments: argparse.Namespace, catalog, kernels, table, parent, rate: float):
    """Generate one run's recipe; return it."""
    from stochastics.recipe import GridDeclaration
    from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
    from stochastics.sampling.stratify import MagnitudeStratification
    from stochastics.transposition.designs import ParametricTranspositionDesign

    grid = GridDeclaration(time_step_hours=1.0, window_steps=672, critical_duration_hours=CRITICAL_DURATION_HOURS,
                           antecedent_offset_steps=0, anchor_year=2001, anchor_day_of_month=15, unit_system="USCustomary")
    magnitude = (MagnitudeStratification(min_aep=MIN_AEP, max_aep=MAX_AEP, number_of_bins=BINS, scale="normal",
                                         rule="uniform_in_probability") if arguments.mode == "annual" else None)
    design = ParametricTranspositionDesign(parent, DEPTH_UNITS, BAND_ENDS, magnitude=magnitude, pattern_pairing="knn",
                                           pattern_neighbours=NEIGHBOURS, scaling_mode=arguments.scaling)
    design.bind_depth_table(table)
    if arguments.mode == "annual":
        return generate_sst_fixed_quota(design, catalog, kernels, grid=grid, events_per_stratum=arguments.events // BINS,
                                        master_seed=MASTER_SEED, weight_scope="fixed-quota-annual", storm_rate=rate)
    years = max(1, int(round(arguments.events / rate)))
    return generate_sst_poisson_years(design, catalog, kernels, grid=grid, years=years, master_seed=MASTER_SEED,
                                      below_threshold="empirical", storm_rate=rate)


def main() -> int:
    """Run one timed generation and merge its result into the receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--catalog", "--catalog-receipt", "--geometry", "--cache", "--summary", "--receipt", "--label"):
        parser.add_argument(name, required=True)
    parser.add_argument("--mode", choices=("annual", "poisson"), required=True)
    parser.add_argument("--scaling", choices=("entire_pattern", "peak_duration_window"), default="entire_pattern")
    parser.add_argument("--events", type=int, default=10_000)
    parser.add_argument("--profile", help="write a cProfile summary (top 40 by cumulative time) to this file")
    parser.add_argument("--rainfall-fingerprint", help="the catalog's verified rainfall fingerprint (otherwise one "
                        "pass over every block computes it on first use)")
    arguments = parser.parse_args()
    started = time.perf_counter()
    inputs = load_inputs(arguments)
    loaded = time.perf_counter() - started
    profile = cProfile.Profile() if arguments.profile else None
    started = time.perf_counter()
    if profile is not None:
        profile.enable()
    recipe = generate(arguments, *inputs)
    if profile is not None:
        profile.disable()
        with open(arguments.profile, "w", encoding="utf-8") as handle:
            pstats.Stats(profile, stream=handle).sort_stats("cumulative").print_stats(40)
    seconds = time.perf_counter() - started
    strata = recipe.strata.content_sha256 if recipe.strata is not None else ""
    entry = {"mode": arguments.mode, "scaling": arguments.scaling, "requested_events": arguments.events,
             "rows": int(recipe.events().rows), "generation_seconds": seconds, "load_seconds": loaded,
             "identity": [recipe.manifest.fingerprint, recipe.events().content_sha256, strata],
             "rainfall_fingerprint_supplied": arguments.rainfall_fingerprint is not None,
             "platform": platform.platform()}
    path = Path(arguments.receipt)
    document = json.loads(path.read_text("utf-8")) if path.exists() else {}
    document.setdefault("runs", {})[f"{arguments.label}:{arguments.mode}:{arguments.scaling}:{arguments.events}"] = entry
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(entry, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
