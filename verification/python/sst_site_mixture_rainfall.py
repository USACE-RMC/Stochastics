"""Rainfall-only verification of site-mixture importance sampling for nonparametric SST, without routing.

The nonparametric event law is a finite law over the catalog's storm-placement pairs: pair ``j`` with nominal mass
``p_j`` (the uniform design's), basin depth ``D_j`` and sub-basin depths ``S_jk`` (the critical-duration FFT
tables of the basin and of every sub-basin, ``sst_regional_depth_tables.py --subbasins``). Sub-basin average
precipitation has no competing effects (no routing, reservoirs or state), so the precision of an importance design
there can be computed exactly and then confirmed by real importance-sampled replicates:

1. Each site's levels are the exact annual AEP 0.01 and 0.001 depths of the Poisson law ``1 - exp(-lambda P_e(q))``,
   with ``P_e(q) = sum_j p_j 1(x_j > q)``.
2. For a proposal ``q = p h`` the self-normalized estimator of ``P_e`` has the asymptotic variance
   ``(1/n) sum_j p_j (I_j - P_e)^2 / h_j``, exact over the full pair law; the annual standard error is that times
   ``lambda exp(-lambda P_e)``. It is divided by the FFRD baseline, a naive run of 2,000 synthetic years,
   ``sqrt(P (1 - P) / 2000)`` (graded at 1.0, up to 1.25 reported as similar).
3. The axis shares of the site mixture are chosen by a minimax iteration on those exact ratios: each axis's share
   is scaled by its own site's ratio relative to the mean, until the worst ratio stops falling.
4. ``R`` replicates of ``n`` real importance draws (``SiteMixture.sample``) over 45 water-year cells are read with
   the water-year cell estimator (``stochastics.sampling.cells.estimate_cells``); their spread is the empirical
   standard error and their mean is checked against the exact AEP (``|z| <= 3``). The weights ``p / q`` are exact
   likelihood ratios, so the graded read is the ordinary estimator (``normalization="ordinary"``), which is
   unbiased; the self-normalized read is reported beside it with its ``O(1/n)`` bias.

The output receipt records, per design, the worst and median ratios at 10,000 and 20,000 events, the basin ratio,
the predicted against the empirical standard errors, the largest weight and the Kish effective sample sizes.

Usage::

    python verification/python/sst_site_mixture_rainfall.py --depth-table <the basin pair table npz> \\
        --subbasin-axes <the sub-basin axes folder> --rate <events a year> --receipt <receipt json>
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from stochastics.sampling.cells import estimate_cells
from stochastics.sampling.site_mixture import SiteMixture, severity_bands

AEPS = (0.01, 0.001)
"""The graded annual exceedance probabilities."""
FFRD_YEARS = 2_000
"""The synthetic years of the FFRD naive baseline."""
TENFOLD_EVENTS = 100_000
"""The naive events of the tenfold comparison (information only)."""
BUDGETS = (10_000, 20_000)
"""The importance events of each design."""
CELLS = 45
"""The water-year cells the replicates are spread over (rainfall does not depend on the cell)."""
SIMILAR = 1.25
"""Ratios above 1.0 and up to this are reported as similar and flagged."""
SHAPES = {"shoulder": (0.1, 0.5, 0.3, 0.1), "middle": (0.1, 0.4, 0.3, 0.2), "tail": (0.1, 0.3, 0.3, 0.3)}
"""Band shapes of every axis component over the default tops (0.9, 0.09, 0.009 and 0.001 of the mass)."""


def load(depth_table: Path, axes_folder: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the nominal law and every site's pair depths (the basin first), checking the axes' binding."""
    table = np.load(depth_table)
    nominal = np.asarray(table["nominal_probabilities"], dtype=np.float64)
    nominal = nominal / math.fsum(nominal.tolist())
    sites = {"basin": np.asarray(table["depths"], dtype=np.float64)}
    for path in sorted(axes_folder.glob("*.npz")):
        axis = np.load(path)
        if axis["depths"].size != nominal.size:
            raise ValueError(f"{path.name} does not hold one depth per basin pair.")
        if "context_fingerprint" in table.files and \
                str(axis["basin_context_fingerprint"]) != str(table["context_fingerprint"]):
            raise ValueError(f"{path.name} was built on another basin table.")
        sites[path.stem] = np.asarray(axis["depths"], dtype=np.float32)
    return nominal, sites


def levels(nominal: np.ndarray, values: np.ndarray, rate: float) -> dict[float, dict[str, float]]:
    """Return each AEP's exact level and event exceedance of one site (the strict survival at a tie boundary)."""
    order = np.argsort(values, kind="stable")[::-1]
    sorted_values = values[order]
    survival = np.cumsum(nominal[order])
    out = {}
    for aep in AEPS:
        target = -math.log1p(-aep) / rate
        k = int(np.searchsorted(survival, target))
        level = float(sorted_values[min(k, sorted_values.size - 1)])
        event = float(nominal[values > level].sum())
        out[aep] = {"level": level, "event": event, "annual": -math.expm1(-rate * event)}
    return out


def axis_factors(nominal: np.ndarray, sites: dict[str, np.ndarray], shape: tuple[float, ...]) -> dict[str, np.ndarray]:
    """Return every axis's band density ``g_k`` (float32), an empty band's share passed to the others."""
    factors = {}
    shares = np.asarray(shape)
    for name, values in sites.items():
        band, masses = severity_bands(values, nominal)
        used = np.where(masses > 0.0, shares, 0.0)
        used = used / used.sum()
        density = np.divide(used, masses, out=np.zeros_like(used), where=masses > 0.0)
        factors[name] = density[band].astype(np.float32)
    return factors


def predicted_ratios(nominal: np.ndarray, sites: dict[str, np.ndarray], truth: dict, ratio: np.ndarray,
                     rate: float, events: int) -> dict[str, float]:
    """Return every site's exact predicted SE ratio to the FFRD baseline at ``events`` importance events."""
    out = {}
    weight = nominal / ratio
    for name, values in sites.items():
        for aep in AEPS:
            t = truth[name][aep]
            indicator = values > t["level"]
            variance = float(np.sum(weight * (indicator - t["event"]) ** 2)) / events
            se = rate * math.exp(-rate * t["event"]) * math.sqrt(variance)
            out[f"{name}|{aep}"] = se / math.sqrt(t["annual"] * (1 - t["annual"]) / FFRD_YEARS)
    return out


def minimax_shares(nominal: np.ndarray, sites: dict[str, np.ndarray], truth: dict, factors: dict[str, np.ndarray],
                   defensive: float, rate: float, iterations: int = 12, power: float = 1.0) -> tuple[dict, dict]:
    """Return the axis shares that minimize the worst site ratio (multiplicative updates on each axis's own site)."""
    names = list(sites)
    alpha = np.full(len(names), 1.0 / len(names))
    best = (math.inf, None, None)
    for _ in range(iterations):
        mixed = np.zeros(nominal.size)
        for a, name in zip(alpha, names):
            mixed += a * factors[name]
        ratio = defensive + (1 - defensive) * mixed
        predicted = predicted_ratios(nominal, sites, truth, ratio, rate, BUDGETS[-1])
        worst = max(predicted.values())
        if worst < best[0]:
            best = (worst, dict(zip(names, alpha.tolist())), predicted)
        own = np.array([max(predicted[f"{name}|{aep}"] for aep in AEPS) for name in names])
        alpha = alpha * (own / own.mean()) ** power
        alpha = alpha / alpha.sum()
    return best[1], best[2]


def replicate(mixture: SiteMixture, sites: dict[str, np.ndarray], truth: dict, rate: float, events: int,
              replicates: int, seed: int) -> dict:
    """Return the empirical standard errors, biases and weight diagnostics of ``replicates`` importance runs."""
    rng = np.random.default_rng(seed)
    names = list(sites)
    estimates = {f"{name}|{aep}": np.empty(replicates) for name in names for aep in AEPS}
    normalized = {key: np.empty(replicates) for key in estimates}
    max_weight, ess = 0.0, []
    cells = np.arange(events) % CELLS
    for r in range(replicates):
        items = mixture.sample(rng.random(events))
        weight = np.exp(mixture.log_likelihood_ratio(items))
        max_weight = max(max_weight, float(weight.max() / weight.mean()))
        ess.append(float(weight.sum() ** 2 / np.sum(weight ** 2)))
        for name in names:
            values = np.asarray(sites[name][items], dtype=np.float64)
            grid = np.array([truth[name][aep]["level"] for aep in AEPS])
            result = estimate_cells(cells, values, grid, weights=weight, rate=rate, normalization="ordinary")
            relative = estimate_cells(cells, values, grid, weights=weight, rate=rate)
            for i, aep in enumerate(AEPS):
                estimates[f"{name}|{aep}"][r] = result.probability[i]
                normalized[f"{name}|{aep}"][r] = relative.probability[i]
    out = {}
    for key, values in estimates.items():
        name, aep = key.split("|")
        t = truth[name][float(aep)]
        se = float(values.std(ddof=1))
        baseline = math.sqrt(t["annual"] * (1 - t["annual"]) / FFRD_YEARS)
        tenfold = math.sqrt(t["annual"] * (1 - t["annual"]) / (TENFOLD_EVENTS / rate))
        other = normalized[key]
        other_se = float(other.std(ddof=1))
        out[key] = {"mean": float(values.mean()), "se": se, "ffrd_ratio": se / baseline, "tenfold_ratio": se / tenfold,
                    "z": (float(values.mean()) - t["annual"]) / (se / math.sqrt(replicates)) if se > 0 else 0.0,
                    "self_normalized_mean": float(other.mean()), "self_normalized_se": other_se,
                    "self_normalized_z": (float(other.mean()) - t["annual"]) / (other_se / math.sqrt(replicates))
                    if other_se > 0 else 0.0}
    return {"sites": out, "max_relative_weight": max_weight, "ess_ratio_median": float(np.median(ess)) / events}


def summarize(ratios: dict[str, float]) -> dict:
    """Return the worst and median ratio at each AEP, the basin's, and the flagged sites."""
    out = {}
    for aep in AEPS:
        values = {k: v for k, v in ratios.items() if k.endswith(f"|{aep}")}
        worst = max(values, key=values.get)
        out[str(aep)] = {"worst": values[worst], "worst_site": worst.split("|")[0],
                         "median": float(np.median(list(values.values()))), "basin": values[f"basin|{aep}"],
                         "failing": sorted(k.split("|")[0] for k, v in values.items() if v > SIMILAR),
                         "similar": sorted(k.split("|")[0] for k, v in values.items() if 1.0 < v <= SIMILAR)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depth-table", type=Path, required=True)
    parser.add_argument("--subbasin-axes", type=Path, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    nominal, sites = load(args.depth_table, args.subbasin_axes)
    truth = {name: levels(nominal, values, args.rate) for name, values in sites.items()}
    print(f"loaded {len(sites)} sites over {nominal.size} pairs in {time.perf_counter() - start:.0f} s", flush=True)

    designs = {"naive": None}
    predictions = {"naive": predicted_ratios(nominal, sites, truth, np.ones(nominal.size), args.rate, BUDGETS[-1])}
    for shape_name, shape in SHAPES.items():
        factors = axis_factors(nominal, sites, shape)
        for defensive in (0.1, 0.2):
            basin = defensive + (1 - defensive) * factors["basin"].astype(np.float64)
            predictions[f"basin {shape_name} d{defensive}"] = predicted_ratios(nominal, sites, truth, basin,
                                                                             args.rate, BUDGETS[-1])
            designs[f"basin {shape_name} d{defensive}"] = (shape, defensive, {"basin": 1.0})
            shares, predicted = minimax_shares(nominal, sites, truth, factors, defensive, args.rate)
            predictions[f"sites {shape_name} d{defensive}"] = predicted
            designs[f"sites {shape_name} d{defensive}"] = (shape, defensive, shares)
        del factors
        print(f"shape {shape_name} searched at {time.perf_counter() - start:.0f} s", flush=True)
    worst = {name: summarize(p) for name, p in predictions.items()}
    ranked = sorted((n for n in designs if n != "naive"), key=lambda n: max(worst[n][str(a)]["worst"] for a in AEPS))
    best_basin = next(n for n in ranked if n.startswith("basin"))
    best_sites = next(n for n in ranked if n.startswith("sites"))

    confirmed = {}
    for name in ("naive", best_basin, best_sites):
        if designs[name] is None:
            # A flat axis tilts nothing: h = 1 exactly, the naive law.
            mixture = SiteMixture.build(nominal, {"flat": np.zeros(nominal.size)}, defensive=0.0)
        else:
            shape, defensive, shares = designs[name]
            mixture = SiteMixture.build(nominal, {k: sites[k] for k in shares}, shares=shares, defensive=defensive,
                                        band_shares=shape)
        confirmed[name] = {"fingerprint": mixture.fingerprint, "max_weight": mixture.max_weight, "budgets": {}}
        for events in BUDGETS:
            result = replicate(mixture, sites, truth, args.rate, events, args.replicates, args.seed + events)
            ratios = {k: v["ffrd_ratio"] for k, v in result["sites"].items()}
            confirmed[name]["budgets"][str(events)] = {
                "summary": summarize(ratios), "max_abs_z": max(abs(v["z"]) for v in result["sites"].values()),
                "self_normalized_max_abs_z": max(abs(v["self_normalized_z"]) for v in result["sites"].values()),
                "max_relative_weight": result["max_relative_weight"], "ess_ratio_median": result["ess_ratio_median"],
                "tenfold_worst": {str(a): max(v["tenfold_ratio"] for k, v in result["sites"].items()
                                              if k.endswith(f"|{a}")) for a in AEPS},
                "sites": result["sites"]}
            s = confirmed[name]["budgets"][str(events)]["summary"]
            print(f"{name} @ {events}: worst {s['0.01']['worst']:.3f}/{s['0.001']['worst']:.3f}, median "
                  f"{s['0.01']['median']:.3f}/{s['0.001']['median']:.3f}, basin {s['0.01']['basin']:.3f}/"
                  f"{s['0.001']['basin']:.3f}, |z| max {confirmed[name]['budgets'][str(events)]['max_abs_z']:.2f} "
                  f"(self-normalized "
                  f"{confirmed[name]['budgets'][str(events)]['self_normalized_max_abs_z']:.2f}), "
                  f"{time.perf_counter() - start:.0f} s", flush=True)
    receipt = {"script": "verification/python/sst_site_mixture_rainfall.py", "pairs": int(nominal.size),
               "sites": list(sites), "rate": args.rate, "aeps": list(AEPS), "ffrd_years": FFRD_YEARS,
               "tenfold_events": TENFOLD_EVENTS, "cells": CELLS, "replicates": args.replicates, "seed": args.seed,
               "truth": {n: {str(a): v for a, v in t.items()} for n, t in truth.items()},
               "predicted": {n: {"summary": worst[n], "design": None if designs[n] is None else
                                 {"shape": list(designs[n][0]), "defensive": designs[n][1], "shares": designs[n][2]}}
                             for n in predictions},
               "confirmed": confirmed, "seconds": round(time.perf_counter() - start, 1)}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({n: worst[n] for n in ("naive", best_basin, best_sites)}, indent=1), flush=True)


if __name__ == "__main__":
    main()
