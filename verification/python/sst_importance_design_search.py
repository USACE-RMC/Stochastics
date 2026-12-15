"""Search importance-sampling designs for SST on a routed naive run, without routing.

For each candidate design (severity bands on the nominal pair law of the FFT critical-duration basin depth, an
allocation of the events over the bands, a defensive share) this script predicts the standard error of the
water-year cell estimator (``stochastics.sampling.cells``) at the naive run's AEP 0.01 and 0.001 levels of every
routed target, and divides it by the naive run's own standard error.

The prediction uses the moments of the naive events. The variance of the cell estimator at a level ``q`` is

    Var = sum_c m_c^2 lambda^2 exp(-2 Lambda_c) sum_s pi_s^2 P_cs (1 - P_cs) / n_cs,

with ``P_cs`` the share of the naive events of water year ``c`` and band ``s`` above ``q`` (the naive events are
draws of the nominal pair law, so a band's events are draws of the law conditioned on the band), shrunk to the
band's pooled share where a cell has few events. The naive standard error is the binomial one over its synthetic
years, ``sqrt(P (1 - P) / Y)``.

Two searches run. The first stratifies the events on bands of the basin severity rank and allocates them over the
water-year cells and bands (Neyman, minimax over the key sites, with a uniform floor). The second, given
``--regions``, draws from a defensive mixture of band-stratified components on the basin and the regional severity
ranks (``sst_regional_depth_tables.py``), weighted by the balance heuristic, and allocates over the cells. Both fit
their allocations on the even synthetic years and score on the odd ones.

Grading: the graded baseline is the naive run FFRD studies make today,
2,000 synthetic years at the record rate (about 20,000 events). The FFRD ratio is SE_IS(10k) over the naive standard
error at 2,000 years, ``sqrt(P (1 - P) / 2000)``, which is the tenfold ratio times ``sqrt(2000 / Y)`` for a naive run
of ``Y`` years; a design passes at most 1.0 (up to 1.25 reported as similar and flagged), and the same at 20,000
importance events (a further factor ``1 / sqrt(2)``) is reported beside it. The tenfold ratio SE_IS(10k) over the
naive run's own standard error is reported as information only. Both are graded at the key sites only, the sub-basin average precipitation
(``--precipitation``, from ``sst_subbasin_precipitation.py``), the headwater flows and the basin outlet flow at the
Dallas floodway (``GRADED_FLOWS``, peak and 3-day). Dam pools and the other routed or
interior flows carry reservoir state, operations and routing, and are reported with their ratios, ungraded.

A parametric run (a ``ParametricTranspositionDesign`` recipe) is searched on its parent: the severity rank of an
event is the event law's cumulative probability at its target basin depth, read from the naive events themselves
(equal weights, ties by event order), so the bands are bands of the parent's magnitude, the strata a parametric
importance design draws. The pattern law given the magnitude (``pattern_pairing``) is part of the target model and
carries no ratio; the regional and sub-basin axes are ranks on the nonparametric pair law and are refused. No depth
table is read.

Resampling the naive events into emulated importance-sampled runs is not done: at 10,000 draws concentrated in the
tail it repeats the few naive tail events and understates the variance.

Usage::

    python verification/python/sst_importance_design_search.py --run <the naive run folder> \
        --depth-table <the run's depth-table npz> --regions <the regional depths folder> \
        --out <the output folder> \
        --receipt verification/python/receipts/sst_importance_design_search.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from stochastics.recipe.initial_conditions import synthetic_water_years

AEPS = (0.01, 0.001)
BUDGET = 10_000
FFRD_YEARS = 2_000
"""The synthetic years of the FFRD-style naive baseline (about 20,000 events at the record rate)."""
FFRD_FACTOR = 1.0
"""``sqrt(FFRD_YEARS / Y)`` for the loaded naive run of ``Y`` synthetic years; ``load`` sets it."""
SIMILAR = 1.25
"""Ratios above 1.0 and up to this are reported as similar precision and flagged."""
GRADED_FLOWS = ("Bridgeport Inflow", "Elm_Fork_J010", "Clear_Ck_J010", "Little_Elm_Ck_J010", "Trinity_River_at_Dallas")
"""The graded flow sites: the recorded targets that are one headwater sub-basin's outflow,
upstream of any reservoir, reach or confluence (West_Fork_S010, Elm_Fork_S010, Clear_Ck_S010, Little_Elm_Ck_S010),
and the basin outlet at the Dallas floodway (Trinity_River_at_Dallas: it integrates the
whole basin, the flow analogue of the basin average precipitation), peak and 3-day. Every sub-basin's average
precipitation is graded too (``is_key``); every other target is reported without a grade."""


def is_key(name: str) -> bool:
    """Return whether a target name (``load``'s naming) is a graded key site."""
    return name.endswith(" precipitation") or name.rsplit(" [", 1)[0] in GRADED_FLOWS


def summarize(ratio: dict) -> dict:
    """Return the worst key-site tenfold ratios at each AEP and over both, the median over every target, the FFRD
    ratios (``FFRD_FACTOR`` times the tenfold ratio, at 10,000 and 20,000 importance events) and the FFRD flags."""
    key = {k: v for k, v in ratio.items() if is_key(k.split("|")[0])}
    out = {"worst_key": float(max(key.values())), "median_all": float(np.median(list(ratio.values())))}
    for aep in AEPS:
        worst = float(max(v for k, v in key.items() if float(k.split("|")[1]) == aep))
        out[f"worst_key_{aep}"] = worst
        out[f"ffrd_worst_key_{aep}"] = worst * FFRD_FACTOR
        out[f"ffrd_20k_worst_key_{aep}"] = worst * FFRD_FACTOR / math.sqrt(2.0)
    out["ffrd_key_failing"] = sorted(k for k, v in key.items() if v * FFRD_FACTOR > SIMILAR)
    out["ffrd_key_similar"] = sorted(k for k, v in key.items() if 1.0 < v * FFRD_FACTOR <= SIMILAR)
    out["key_failing"] = sorted(k for k, v in key.items() if v > SIMILAR)
    out["key_similar"] = sorted(k for k, v in key.items() if 1.0 < v <= SIMILAR)
    return out


def write_json(path: Path, value: object) -> None:
    """Write JSON with LF line endings on every platform."""
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode("utf-8"))


def _ranks(depths: np.ndarray, nominal: np.ndarray) -> np.ndarray:
    """Return each pair's nominal mass strictly below it in depth (ties broken by table order): its severity rank."""
    order = np.lexsort((np.arange(depths.size), depths))
    below = np.empty(depths.size)
    below[order] = np.cumsum(nominal[order]) - nominal[order]
    return below


def load(run: Path, depth_table: Path | None, regions: Path | None = None, precipitation: Path | None = None,
         subbasin_axes: Path | None = None) -> dict:
    """Return the naive run's events, water years, severity ranks and synthetic-year layout.

    ``regions`` names a folder of ``sst_regional_depth_tables.py`` outputs; each adds a regional severity rank per
    event under the basin's nominal pair law. ``precipitation`` names the ``sst_subbasin_precipitation.py`` output,
    whose sub-basin depths join the targets as ``<sub-basin> precipitation``. ``subbasin_axes`` names a folder of
    ``sst_regional_depth_tables.py --subbasins`` outputs: one more severity axis per sub-basin, kept beside the
    regional axes and listed in ``subbasin_axes``.
    """
    events = np.load(run / "events" / "B.npz")
    recipe = json.loads((run / "recipes" / "B" / "recipe.json").read_text(encoding="utf-8"))
    columns = pq.read_table(run / "recipes" / "B" / "events-00000.parquet",
                            columns=["year_id", "storm_index", "placement_index"])
    year_id = columns["year_id"].to_numpy().astype(np.int64)
    storms = columns["storm_index"].to_numpy().astype(np.int64)
    placements = columns["placement_index"].to_numpy().astype(np.int64)
    if not (np.array_equal(storms, events["storm_indices"]) and np.array_equal(placements, events["placement_indices"])):
        raise ValueError("The event file and the recipe disagree on storms or placements.")
    configuration = recipe["configuration"]
    per_year = configuration["event_dependence"]["per_year"]
    years = int(recipe["counts"]["synthetic_years"])
    global FFRD_FACTOR
    FFRD_FACTOR = math.sqrt(FFRD_YEARS / years)
    seed = int(configuration["event_dependence"]["seed"]["master_seed"])
    chosen = synthetic_water_years(np.asarray(per_year["water_years"]), years, seed)
    water_years = np.asarray(per_year["water_years"], dtype=np.int64)
    cell = np.searchsorted(water_years, chosen[year_id])

    design = configuration.get("design")
    parametric = isinstance(design, dict) and design.get("type") == "ParametricTranspositionDesign"
    if parametric:
        if regions is not None or subbasin_axes is not None:
            raise ValueError("A parametric run is searched on its parent alone; the regional and sub-basin axes are "
                             "ranks on the nonparametric pair law.")
        target = np.asarray(events["target_basin_average_depths"], dtype=np.float64)
        rank = _ranks(target, np.full(target.size, 1.0 / target.size))
        severity, depths, nominal, position = target, None, None, None
    else:
        if depth_table is None:
            raise ValueError("A nonparametric run needs its --depth-table.")
        table = np.load(depth_table)
        depths, nominal = table["depths"], table["nominal_probabilities"]
        below = _ranks(depths, nominal)
        width = int(table["placement_indices"].max()) + 1
        keys = table["storm_indices"] * width + table["placement_indices"]
        key_order = np.argsort(keys)
        position = key_order[np.searchsorted(keys[key_order], storms * width + placements)]
        if not np.array_equal(keys[position], storms * width + placements):
            raise ValueError("An event's pair is missing from the depth table.")
        rank, severity = below[position], depths[position]
    names = [f"{n} [{i % 2}]" if t == "Outflow" else f"{n} elevation" for i, (n, t) in
             enumerate(zip(events["target_element_names"], events["target_output_types"]))]
    regional = {}
    folders = [(folder, group) for folder, group in ((regions, "region"), (subbasin_axes, "subbasin"))
               if folder is not None]
    groups = {}
    for path, group in ((path, group) for folder, group in folders for path in sorted(folder.glob("*.npz"))):
        if path.stem in groups:
            raise ValueError(f"The axis {path.stem} is given twice.")
        groups[path.stem] = group
        axis = np.load(path)
        if axis["depths"].size != depths.size:
            raise ValueError(f"{path.name} does not hold one depth per basin pair.")
        if "context_fingerprint" in table.files and \
                str(axis["basin_context_fingerprint"]) != str(table["context_fingerprint"]):
            raise ValueError(f"{path.name} was built on another basin table.")
        regional[path.stem] = _ranks(axis["depths"], nominal)[position]
    outcomes = np.asarray(events["outcomes"])
    if precipitation is not None:
        rain = np.load(precipitation)
        if not (np.array_equal(rain["storm_indices"], storms) and np.array_equal(rain["placement_indices"], placements)):
            raise ValueError(f"{precipitation.name} was written for another run's events.")
        outcomes = np.vstack([outcomes, rain["depths"]])
        names = names + [f"{n} precipitation" for n in rain["names"]]
    return {"outcomes": outcomes, "names": names, "year_id": year_id, "years": years, "cell": cell,
            "cells": water_years.size, "rank": rank, "severity": severity, "regional": regional,
            "parametric": parametric,
            "subbasin_axes": sorted(n for n, g in groups.items() if g == "subbasin"),
            "rate": float(recipe["annualization"].get("arrival_rate") or configuration["poisson_years"]["arrival_rate"])}


def naive_levels(data: dict) -> dict:
    """Return each target's naive level and standard error at every AEP (annual maxima of the synthetic years)."""
    out = {}
    for t, name in enumerate(data["names"]):
        maxima = np.full(data["years"], -np.inf)
        np.maximum.at(maxima, data["year_id"], data["outcomes"][t])
        ordered = np.sort(maxima)[::-1]
        for aep in AEPS:
            k = int(round(aep * data["years"]))
            level = 0.5 * (ordered[k - 1] + ordered[k])
            p = float(np.mean(maxima > level))
            out[(name, aep)] = {"level": float(level), "p": p, "se": math.sqrt(p * (1 - p) / data["years"]),
                                "exceeding_events": int(np.sum(data["outcomes"][t] > level))}
    return out


def cell_band_moments(data: dict, levels: dict, edges: np.ndarray, rows: np.ndarray, prior: float = 2.0) -> dict:
    """Return per (cell, band) exceedance shares from the naive events in ``rows``, shrunk to the pooled band share.

    ``P_cs = (k_cs + prior Pbar_s) / (n_cs + prior)``: cells with few naive events in a band borrow the pooled share.
    """
    band = np.clip(np.searchsorted(edges, data["rank"][rows], side="right") - 1, 0, edges.size - 2)
    cell = data["cell"][rows]
    cells, bands = data["cells"], edges.size - 1
    key = cell * bands + band
    counts = np.bincount(key, minlength=cells * bands).reshape(cells, bands).astype(float)
    pooled_counts = counts.sum(axis=0)
    if np.any(pooled_counts < 5):
        return {}
    shares = {}
    for t, name in enumerate(data["names"]):
        values = data["outcomes"][t][rows]
        for aep in AEPS:
            exceed = values > levels[(name, aep)]["level"]
            k = np.bincount(key, weights=exceed, minlength=cells * bands).reshape(cells, bands)
            pooled = k.sum(axis=0) / pooled_counts
            shares[(name, aep)] = (k + prior * pooled) / (counts + prior)
    return {"masses": np.diff(edges), "shares": shares, "cells": cells}


def unit_variances(data: dict, moments: dict) -> dict:
    """Return each (target, AEP) variance contribution B_cs of one event in (cell, band) (Var = sum B / n)."""
    pi, cells, rate = moments["masses"], moments["cells"], data["rate"]
    out = {}
    for key, share in moments["shares"].items():
        intensity = rate * share @ pi
        out[key] = (1.0 / cells) ** 2 * rate ** 2 * np.exp(-2 * intensity)[:, None] * pi[None, :] ** 2 \
            * share * (1 - share)
    return out


def minimax_allocation(units: dict, naive: dict, floor: float, pi: np.ndarray, cells: int,
                       iterations: int = 30) -> np.ndarray:
    """Return a (cell, band) allocation near the minimax of the variance ratios, with a defensive floor.

    Neyman allocation for a weighted sum of normalized variances, ``a ∝ sqrt(sum_t w_t B_t / V_t)``, with the
    target weights raised multiplicatively on the worst ratios (a standard minimax iteration).
    """
    keys = [k for k in units if naive[k]["se"] > 0 and is_key(k[0])]
    weights = np.ones(len(keys))
    defensive = np.repeat(pi[None, :] / cells, cells, axis=0)
    allocation = defensive
    for _ in range(iterations):
        total = sum(w * units[k] / naive[k]["se"] ** 2 for w, k in zip(weights, keys))
        neyman = np.sqrt(total)
        neyman = neyman / neyman.sum()
        allocation = (1 - floor) * neyman + floor * defensive
        ratios = np.array([np.sum(units[k] / (BUDGET * allocation)) / naive[k]["se"] ** 2 for k in keys])
        weights *= ratios / ratios.mean()
        weights /= weights.mean()
    return allocation


def cell_search(data: dict, levels: dict) -> list[dict]:
    """Search band edges and floors with Neyman allocation over cells and bands (minimax over the key sites); fit on
    even years, score odd."""
    fit = np.flatnonzero(data["year_id"] % 2 == 0)
    score = np.flatnonzero(data["year_id"] % 2 == 1)
    tops = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3)
    rows = []
    for count in range(1, 5):
        for chosen in itertools.combinations(tops, count - 1):
            edges = np.array([0.0, *sorted(1 - np.asarray(chosen)), 1.0])
            fitted, scored = cell_band_moments(data, levels, edges, fit), cell_band_moments(data, levels, edges, score)
            if not fitted or not scored:
                continue
            units_fit, units_score = unit_variances(data, fitted), unit_variances(data, scored)
            for floor in (0.1, 0.2, 0.3):
                allocation = minimax_allocation(units_fit, levels, floor, fitted["masses"], data["cells"])
                ratio = {k: math.sqrt(np.sum(units_score[k] / (BUDGET * allocation))) / levels[k]["se"]
                         for k in units_score if levels[k]["se"] > 0}
                ratio = {f"{k}|{a}": v for (k, a), v in ratio.items()}
                rows.append({"tops": list(chosen), "floor": floor, "bands": count, **summarize(ratio),
                             "allocation": allocation.tolist(), "ratio": ratio})
    rows.sort(key=lambda r: r["worst_key"])
    return rows


MIXTURE_TOPS = (1e-3, 1e-2, 0.1)
"""Band tops of every mixture axis: bands of nominal mass 0.9, 0.09, 0.009 and 0.001 on the axis's severity rank."""
MIXTURE_SHAPES = {"flat": (0.25, 0.25, 0.25, 0.25), "tail": (0.1, 0.3, 0.3, 0.3), "steep": (0.1, 0.2, 0.3, 0.4),
                  "middle": (0.1, 0.4, 0.3, 0.2), "shoulder": (0.1, 0.5, 0.3, 0.1), "wide": (0.2, 0.4, 0.25, 0.15),
                  "broad": (0.3, 0.4, 0.2, 0.1)}
"""Shares of one axis's draws over its bands, lowest band first."""


def axis_density(rank: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Return q_a / p of each event under one band-stratified axis component (band share over band mass)."""
    edges = np.array([0.0, *sorted(1 - np.asarray(MIXTURE_TOPS)), 1.0])
    band = np.clip(np.searchsorted(edges, rank, side="right") - 1, 0, edges.size - 2)
    return np.asarray(shares)[band] / np.diff(edges)[band]


def mixture_unit_variances(data: dict, levels: dict, weight: np.ndarray, rows: np.ndarray,
                           prior: float = 2.0) -> dict:
    """Return each (target, AEP) per-cell variance of one mixture draw, from the naive events in ``rows``.

    Within a cell the self-normalized share of a draw from q has variance ``E_p[w (I - P_c)^2] / n`` with
    ``w = p / q``; the moments ``E_p[w I | c]``, ``E_p[w | c]`` and ``P_c`` are cell means of the naive events,
    shrunk to their pooled means with ``prior`` pseudo-events (as ``cell_band_moments`` does).
    """
    cells, rate = data["cells"], data["rate"]
    cell = data["cell"][rows]
    counts = np.bincount(cell, minlength=cells).astype(float)
    w = weight[rows]
    w_mean = (np.bincount(cell, weights=w, minlength=cells) + prior * w.mean()) / (counts + prior)
    out = {}
    for t, name in enumerate(data["names"]):
        values = data["outcomes"][t][rows]
        for aep in AEPS:
            exceed = (values > levels[(name, aep)]["level"]).astype(float)
            p = (np.bincount(cell, weights=exceed, minlength=cells) + prior * exceed.mean()) / (counts + prior)
            wi = (np.bincount(cell, weights=w * exceed, minlength=cells) + prior * (w * exceed).mean()) \
                / (counts + prior)
            moment = np.maximum(wi * (1 - 2 * p) + p ** 2 * w_mean, 0.0)
            out[(name, aep)] = (1.0 / cells) ** 2 * rate ** 2 * np.exp(-2 * rate * p) * moment
    return out


def cell_minimax(units: dict, naive: dict, floor: float, cells: int, iterations: int = 30) -> np.ndarray:
    """Return a cell allocation near the minimax of the key-site variance ratios, with a uniform floor."""
    keys = [k for k in units if naive[k]["se"] > 0 and is_key(k[0])]
    weights = np.ones(len(keys))
    uniform = np.full(cells, 1.0 / cells)
    allocation = uniform
    for _ in range(iterations):
        total = sum(w * units[k] / naive[k]["se"] ** 2 for w, k in zip(weights, keys))
        neyman = np.sqrt(total) / np.sqrt(total).sum()
        allocation = (1 - floor) * neyman + floor * uniform
        ratios = np.array([np.sum(units[k] / (BUDGET * allocation)) / naive[k]["se"] ** 2 for k in keys])
        weights *= ratios / ratios.mean()
        weights /= weights.mean()
    return allocation


def _axis_sets(data: dict) -> dict[str, list[list[str]]]:
    """Return the candidate axis sets of a mixture: the regional axes, the sub-basin axes, and both groups."""
    sub = set(data.get("subbasin_axes", ()))
    region_names = sorted(n for n in data["regional"] if n not in sub)
    return {"regions": [region_names], "subbasins": [sorted(sub)], "both": [region_names, sorted(sub)]}


def mixture_search(data: dict, levels: dict) -> list[dict]:
    """Search defensive mixtures of the basin and regional severity axes; fit cell allocations on even years.

    Each candidate draws a share ``defensive`` from the target law, a share of the rest split equally over a set of
    axes (the regional ones, the sub-basin ones, or both, half to each group), and the remainder from the basin axis;
    every axis component is band-stratified with one shape. Its weight is ``p / q`` with ``q / p`` the mixture of the
    components' density ratios (the balance heuristic), so it never exceeds ``1 / defensive``. Each row records the
    fit half's worst key ratio beside the score half's.
    """
    fit = np.flatnonzero(data["year_id"] % 2 == 0)
    score = np.flatnonzero(data["year_id"] % 2 == 1)
    axis_sets = {name: groups for name, groups in _axis_sets(data).items() if all(groups)}
    rows = []
    for shape_name, shape in MIXTURE_SHAPES.items():
        basin = axis_density(data["rank"], shape)
        dens = {n: axis_density(data["regional"][n], shape) for n in data["regional"]}
        for set_name, groups in (axis_sets.items() if axis_sets else [("none", [])]):
            group_mean = [sum(dens[n] for n in group) / len(group) for group in groups]
            for defensive in (0.1, 0.2):
                for share in ((0.0, 0.25, 0.5, 0.75, 1.0) if groups else (0.0,)):
                    if share == 0.0 and set_name not in ("regions", "none"):
                        continue
                    density = defensive + (1 - defensive) * (1 - share) * basin
                    for part in group_mean:
                        density = density + (1 - defensive) * share / len(group_mean) * part
                    weight = 1.0 / density
                    units_fit = mixture_unit_variances(data, levels, weight, fit)
                    units_score = mixture_unit_variances(data, levels, weight, score)
                    for floor in (0.1, 0.3):
                        allocation = cell_minimax(units_fit, levels, floor, data["cells"])
                        ratio, fitted = ({f"{k}|{a}": math.sqrt(np.sum(u[(k, a)] / (BUDGET * allocation)))
                                          / levels[(k, a)]["se"] for (k, a) in u if levels[(k, a)]["se"] > 0}
                                         for u in (units_score, units_fit))
                        rows.append({"shape": shape_name, "axes": set_name, "defensive": defensive,
                                     "regional_share": share, "floor": floor, "max_weight": float(weight.max()),
                                     **summarize(ratio), "fit_worst_key": summarize(fitted)["worst_key"],
                                     "allocation": allocation.tolist(), "ratio": ratio})
    rows.sort(key=lambda r: r["worst_key"])
    return rows


def _print_rows(title: str, rows: list[dict], describe) -> None:
    """Print the best rows of one search and the key sites of its best row."""
    print(title)
    for row in rows[:8]:
        print(f"  key {row['worst_key']:.3f} (0.01 {row['worst_key_0.01']:.3f}, 0.001 {row['worst_key_0.001']:.3f}) "
              f"median {row['median_all']:.3f}  FFRD 10k (0.01 {row['ffrd_worst_key_0.01']:.3f}, "
              f"0.001 {row['ffrd_worst_key_0.001']:.3f})  {describe(row)}")
    best = rows[0]
    for key, value in sorted(best["ratio"].items(), key=lambda kv: -kv[1])[:12]:
        print(f"    {value:.3f} {key}{'  [key]' if is_key(key.split('|')[0]) else ''}")


def _receipt_rows(rows: list[dict], count: int = 10) -> list[dict]:
    """Return the best rows without their allocations, keeping the key-site ratios only."""
    out = []
    for row in rows[:count]:
        kept = {k: v for k, v in row.items() if k not in ("allocation", "ratio")}
        kept["key_ratio"] = {k: v for k, v in row["ratio"].items() if is_key(k.split("|")[0])}
        out.append(kept)
    return out


def _mixture_ratio(data: dict, levels: dict, axes: list[np.ndarray], alpha: np.ndarray, defensive: float,
                   floor: float, fit: np.ndarray, score: np.ndarray) -> tuple[dict, dict, np.ndarray, float]:
    """Return the fit-half and score-half ratios of one mixture (axis weights ``alpha``), its allocation and max weight."""
    density = defensive + (1 - defensive) * sum(a * axis for a, axis in zip(alpha, axes))
    weight = 1.0 / density
    units_fit = mixture_unit_variances(data, levels, weight, fit)
    units_score = mixture_unit_variances(data, levels, weight, score)
    allocation = cell_minimax(units_fit, levels, floor, data["cells"])
    ratios = []
    for units in (units_fit, units_score):
        ratios.append({f"{k}|{a}": math.sqrt(np.sum(units[(k, a)] / (BUDGET * allocation))) / levels[(k, a)]["se"]
                       for (k, a) in units if levels[(k, a)]["se"] > 0})
    return ratios[0], ratios[1], allocation, float(weight.max())


def axis_weight_search(data: dict, levels: dict, best: dict, rounds: int = 4) -> list[dict]:
    """Tune the axis weights of the best mixture by coordinate search on the fit half's worst key-site ratio.

    Starting from ``best`` (basin and the equal regional split), each round tries each axis's weight times 0.5, 1.5
    and 2 (renormalized) and keeps a change that lowers the fit half's worst key ratio. Every kept step is scored on
    the odd years, so the reported ratios are not the ones the search minimized.
    """
    fit = np.flatnonzero(data["year_id"] % 2 == 0)
    score = np.flatnonzero(data["year_id"] % 2 == 1)
    groups = _axis_sets(data)[best.get("axes", "regions")]
    regional = [n for group in groups for n in group]
    shape = MIXTURE_SHAPES[best["shape"]]
    axes = [axis_density(data["rank"], shape)] + [axis_density(data["regional"][r], shape) for r in regional]
    alpha = np.array([1 - best["regional_share"]] + [best["regional_share"] / len(groups) / len(group)
                                                     for group in groups for _ in group])
    names = ["basin", *regional]
    defensive, floor = best["defensive"], best["floor"]
    fitted, scored, allocation, max_weight = _mixture_ratio(data, levels, axes, alpha, defensive, floor, fit, score)
    current = summarize(fitted)["worst_key"]
    steps = [{"step": 0, "alpha": dict(zip(names, alpha.tolist())), "fit_worst_key": current, **summarize(scored),
              "max_weight": max_weight, "allocation": allocation.tolist(), "ratio": scored}]
    for _ in range(rounds):
        improved = False
        for index in range(len(axes)):
            for factor in (0.5, 1.5, 2.0):
                trial = alpha.copy()
                trial[index] *= factor
                if trial.sum() <= 0:
                    continue
                trial /= trial.sum()
                f, s, a, m = _mixture_ratio(data, levels, axes, trial, defensive, floor, fit, score)
                worst = summarize(f)["worst_key"]
                if worst < current - 1e-3:
                    alpha, current, improved = trial, worst, True
                    steps.append({"step": len(steps), "alpha": dict(zip(names, alpha.tolist())),
                                  "fit_worst_key": current, **summarize(s), "max_weight": m,
                                  "allocation": a.tolist(), "ratio": s})
                    print(f"  step {len(steps) - 1}: fit {current:.3f} score {steps[-1]['worst_key']:.3f} "
                          f"{names[index]} x{factor}", flush=True)
        if not improved:
            break
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--depth-table", type=Path, default=None,
                        help="the run's pair depth table (nonparametric runs; a parametric run reads none)")
    parser.add_argument("--regions", type=Path, default=None,
                        help="the folder of sst_regional_depth_tables.py outputs (adds the mixture search)")
    parser.add_argument("--precipitation", type=Path, default=None,
                        help="the sst_subbasin_precipitation.py output (adds the graded sub-basin precipitation)")
    parser.add_argument("--subbasin-axes", type=Path, default=None,
                        help="the folder of sst_regional_depth_tables.py --subbasins outputs (one axis per sub-basin)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, default=None)
    args = parser.parse_args()
    data = load(args.run, args.depth_table, args.regions, args.precipitation, args.subbasin_axes)
    levels = naive_levels(data)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "levels.json", {f"{k}|{a}": v for (k, a), v in levels.items()})

    cell_rows = cell_search(data, levels)
    write_json(args.out / "cell-search.json", {"budget": BUDGET, "rows": cell_rows})
    _print_rows("basin bands x cells (stratified; fit on even years, scored on odd):", cell_rows,
                lambda r: f"floor={r['floor']} tops={r['tops']}")
    mixture_rows = mixture_search(data, levels) if data["regional"] else []
    if mixture_rows:
        write_json(args.out / "mixture-search.json", {"budget": BUDGET, "regions": sorted(data["regional"]),
                                                      "tops": list(MIXTURE_TOPS), "rows": mixture_rows})
        _print_rows("defensive mixtures of basin and regional axes x cells:", mixture_rows,
                    lambda r: f"{r['shape']} axes={r['axes']} defensive={r['defensive']} "
                              f"share={r['regional_share']} floor={r['floor']} fit={r['fit_worst_key']:.3f} "
                              f"max_weight={r['max_weight']:.2f}")
    tuned = axis_weight_search(data, levels, mixture_rows[0]) if mixture_rows else []
    if tuned:
        write_json(args.out / "axis-weight-search.json", {"budget": BUDGET, "steps": tuned})
        _print_rows("tuned axis weights (the last kept step, scored on odd years):", [tuned[-1]],
                    lambda r: f"alpha={ {k: round(v, 3) for k, v in r['alpha'].items()} }")
    if args.receipt is not None:
        write_json(args.receipt, {
            "script": "verification/python/sst_importance_design_search.py",
            "run": str(args.run.name), "parametric": data["parametric"], "budget": BUDGET,
            "naive_years": data["years"], "rate": data["rate"],
            "aeps": list(AEPS), "similar": SIMILAR, "ffrd_years": FFRD_YEARS,
            "ffrd_factor": FFRD_FACTOR, "graded_flows": list(GRADED_FLOWS),
            "regions": sorted(data["regional"]),
            "cell_search_best": _receipt_rows(cell_rows), "mixture_search_best": _receipt_rows(mixture_rows),
            "axis_weight_steps": _receipt_rows(tuned, count=len(tuned))})


if __name__ == "__main__":
    main()
