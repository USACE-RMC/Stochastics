"""Importance-sampled and stratified designs against plain Monte Carlo: the long-run evidence table.

Runs the problems of the three suite modules (``tests/transposition/test_designs_against_plain_monte_carlo.py``,
``tests/sampling/test_samplers_against_plain_monte_carlo.py`` and
``tests/sampling/test_stratify_against_plain_monte_carlo.py``) with more replications than the suite and records,
per estimator and level: the response threshold, target, mean, run standard deviation, 10th and 90th
percentiles (parametric SST), standard error of the mean, deviations from the target and
from plain Monte Carlo in standard errors, the plain-to-design variance ratio at the same event budget, the
reported-to-observed variance ratio, and the Kish effective sample sizes of the exceeding events (per event) and of
the exceeding years (Poisson years). The script reuses the suite's code, so the suite and this record test the
same estimators on the same problems.

Run from the repository root with ``--output receipt.json``. Use ``--detail`` for the diagnostics at every level.
See ``sampling_report.py`` to rebuild the documentation tables and frequency plots.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import sampling.test_samplers_against_plain_monte_carlo as parametric  # noqa: E402
import sampling.test_stratify_against_plain_monte_carlo as magnitude  # noqa: E402
import transposition.test_designs_against_plain_monte_carlo as nonparametric  # noqa: E402
from stochastics.postprocess.errors import kish_effective_sample_size  # noqa: E402

SST_REPLICATIONS = 400
PARAMETRIC_REPLICATIONS = 200
MAGNITUDE_REPLICATIONS = 1000


def rows_for(problem: str, estimator: str, levels: np.ndarray, truth: np.ndarray, result: dict,
             plain: dict | None,
             plain_variance: np.ndarray | None = None) -> list[dict]:
    """One record per level."""
    records = []
    reference = plain_variance if plain_variance is not None else (None if plain is None else plain["variance"])
    for i, value in enumerate(truth.tolist()):
        sem = float(result["standard_error_of_mean"][i])
        # A deterministic rule (the midpoint) has a between-replication spread at rounding level only.
        deterministic = sem <= 1e-12 * value
        if deterministic:
            sem = 0.0
        record = {"problem": problem, "estimator": estimator, "level": float(levels[i]),
                  "truth": value, "mean": float(result["mean"][i]),
                  "run_sd": 0.0 if deterministic else float(np.sqrt(result["variance"][i])),
                  "standard_error_of_mean": sem, "deterministic": deterministic,
                  "z_truth": (float(result["mean"][i]) - value) / sem if sem > 0 else None}
        if plain is not None:
            combined = float(np.hypot(sem, plain["standard_error_of_mean"][i]))
            record["z_plain"] = (float(result["mean"][i]) - float(plain["mean"][i])) / combined if combined else None
        if reference is not None and not deterministic and result["variance"][i] > 0:
            record["variance_ratio"] = float(reference[i] / result["variance"][i])
        if "reported_variance" in result and not deterministic and result["variance"][i] > 0:
            record["reported_over_observed_variance"] = float(result["reported_variance"][i] / result["variance"][i])
        for key in ("ess_event", "ess_year", "p10", "p90"):
            if key in result:
                record[key] = float(result[key][i])
        records.append(record)
    return records


def nonparametric_rows() -> list[dict]:
    """The nonparametric SST designs."""
    problem = nonparametric.world()
    truth = problem.truth(problem.levels)
    plain = nonparametric.replicate(problem, nonparametric.UniformTranspositionDesign(1), SST_REPLICATIONS)
    rows = rows_for("nonparametric SST", "plain (uniform, 1 stratum)", problem.levels, truth, plain, plain)
    for name, factory in nonparametric.DESIGNS.items():
        rows += rows_for("nonparametric SST", name, problem.levels, truth,
                         nonparametric.replicate(problem, factory(), SST_REPLICATIONS), plain)
    return rows


def parametric_rows() -> list[dict]:
    """The parametric samplers and designs."""
    problem = parametric.world()
    truth = problem.event_truth(problem.levels)
    r = PARAMETRIC_REPLICATIONS
    plain = parametric.iid_replications(problem, lambda u: parametric.iid_band_events(problem, None, u), 4, r)
    rows = rows_for("parametric SST, events", "plain (nominal bands)", problem.levels, truth,
                    plain["ordinary"], plain["ordinary"])
    bands = parametric.iid_replications(
        problem, lambda u: parametric.iid_band_events(problem, parametric.BAND_PROPOSAL, u), 4, r)
    for name, summary in bands.items():
        rows += rows_for("parametric SST, events", f"IID band proposal, {name}", problem.levels, truth,
                         summary, plain["ordinary"])
    for exponent in (0.0, 1.0):
        sampler = parametric.parent_sampler(problem, 8, "uniform_in_probability", exponent)
        proposal = parametric.tail_proposal(sampler)
        result = parametric.iid_replications(
            problem, lambda u, s=sampler, q=proposal: parametric.iid_parent_events(problem, s, q, u), 3, r)
        for name, summary in result.items():
            rows += rows_for("parametric SST, events", f"IID parent bins, exponent {exponent:g}, {name}",
                             problem.levels, truth, summary, plain["ordinary"])
    for rule in ("uniform_in_probability", "importance_weighted", "midpoint", "uniform_in_variate"):
        for exponent in (0.0, 1.0):
            sampler = parametric.parent_sampler(problem, 8, rule, exponent)
            estimates, ess = [], []
            for k in range(r):
                values, weights = parametric.fixed_quota_rows(problem, sampler, parametric.EVENTS,
                                                              parametric.SEED + k)
                exceed = values[:, None] > problem.levels[None, :]
                estimates.append((weights[:, None] * exceed).sum(axis=0))
                ess.append([kish_effective_sample_size(weights[exceed[:, j]]) for j in range(problem.levels.size)])
            summary = parametric.summarize(estimates)
            summary["ess_event"] = np.array(ess).mean(axis=0)
            rows += rows_for("parametric SST, events", f"fixed-quota parent strata, {rule}, exponent {exponent:g}",
                             problem.levels, truth, summary, plain["ordinary"])
    design = parametric.fixed_quota_band_design(problem)
    runs = [parametric.design_estimate(problem, design, parametric.EVENTS, parametric.SEED + k) for k in range(r)]
    rows += rows_for("parametric SST, events", "fixed-quota band design", problem.levels, truth,
                     parametric.design_summary(runs), plain["ordinary"])
    annual = problem.annual_truth(problem.levels)
    naive = parametric.poisson_replications(problem, None, "ordinary", r)
    rows += rows_for("parametric SST, Poisson years", "plain (nominal bands)", problem.levels, annual, naive, naive)
    for normalization in ("ordinary", "self-normalized"):
        rows += rows_for("parametric SST, Poisson years", f"IID band proposal, {normalization}", problem.levels, annual,
                         parametric.poisson_replications(problem, parametric.BAND_PROPOSAL, normalization, r), naive)
    return rows


def magnitude_rows() -> list[dict]:
    """The Mode 2 magnitude stratification's within-bin rules (plain variance exact: ``S (1 - S) / n``)."""
    magnitude.REPLICATIONS = MAGNITUDE_REPLICATIONS
    truth = magnitude.TARGET_AEPS
    exact = truth * (1.0 - truth) / (magnitude.BINS * magnitude.EVENTS_PER_BIN)
    rows = []
    for rule in ("uniform_in_probability", "importance_weighted", "uniform_in_variate", "midpoint"):
        rows += rows_for("Mode 2 magnitude", rule, magnitude.levels(), truth, magnitude.replicate(rule), None, exact)
    return rows


def markdown(rows: list[dict]) -> str:
    """The evidence table."""
    lines = ["| Problem | Estimator | Truth | Mean / truth - 1 | z (truth) | z (plain) | Var ratio | "
             "Reported / observed var | ESS (event) | ESS (year) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def cell(value: object, form: str) -> str:
        return "" if value is None else format(value, form)

    for row in rows:
        lines.append(f"| {row['problem']} | {row['estimator']} | {row['truth']:.3g} | "
                     f"{row['mean'] / row['truth'] - 1.0:+.4f} | {cell(row.get('z_truth'), '+.2f')} | "
                     f"{cell(row.get('z_plain'), '+.2f')} | {cell(row.get('variance_ratio'), '.3g')} | "
                     f"{cell(row.get('reported_over_observed_variance'), '.2f')} | "
                     f"{cell(row.get('ess_event'), '.1f')} | {cell(row.get('ess_year'), '.1f')} |")
    return "\n".join(lines)


def main() -> None:
    """Run every problem and write the receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detail", action="store_true", help="Print all per-level diagnostics instead of the summary")
    args = parser.parse_args()
    start = time.perf_counter()
    rows = nonparametric_rows() + parametric_rows() + magnitude_rows()
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
    receipt = {"script": "verification/python/is_vs_plain_monte_carlo.py", "revision": revision,
               "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
               "k_se": nonparametric.K_SE, "replications": {"nonparametric": SST_REPLICATIONS,
                                                             "parametric": PARAMETRIC_REPLICATIONS,
                                                             "magnitude": MAGNITUDE_REPLICATIONS},
               "budgets": {"nonparametric_events": nonparametric.EVENTS, "parametric_events": parametric.EVENTS,
                           "poisson_years": parametric.YEARS, "magnitude_draws": magnitude.BINS * magnitude.EVENTS_PER_BIN},
               "seconds": round(time.perf_counter() - start, 1), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.detail:
        print(markdown(rows))
    else:
        from sampling_report import EVENTS, YEARS, comparison_table

        print("Spread is the run standard deviation divided by the target. Variance gain = MC variance / IS variance.")
        for title, problem in [("Event exceedance", EVENTS), ("Annual exceedance", YEARS)]:
            print(f"\n## {title}\n")
            print(comparison_table(rows, problem))


if __name__ == "__main__":
    main()
