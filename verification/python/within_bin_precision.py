"""The precision of the six within-bin rules of the magnitude stratification, across the drivers that use it.

The magnitude read of the volume-frequency driver (Mode 1), the rainfall-frequency driver (Mode 2) and the SST
parent strata is the same quadrature: ``MagnitudeStratification`` cuts the annual magnitude law into bins on a
reduced-variate scale and draws non-exceedance probabilities inside each bin by a rule. A routed response that is
monotone in the magnitude exceeds its level exactly when the drawn probability exceeds ``F(q)``, so the estimate
``sum_e w_e 1(p_e > 1 - AEP)`` measures each rule's error with no routing and a closed-form truth.

Each configuration is a driver's bin layout: the scale and bin count it uses, ``EVENTS_PER_BIN`` events per bin,
``REPLICATIONS`` independent replications. For every rule and AEP of the ladder the receipt records the relative
bias, the relative standard deviation and the relative root-mean-square error. The rules' ranking is by the
root-mean-square relative error over the ladder; a rule whose bias exceeds four standard errors of its mean at any
AEP is marked biased.

Run from the repository root: ``python verification/python/within_bin_precision.py --output receipt.json``.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from stochastics.sampling.stratify import CODED_WITHIN_BIN_RULES, WITHIN_BIN_RULES, MagnitudeStratification

ROOT = Path(__file__).resolve().parents[2]
REPLICATIONS = 200
SEED = 20261113
AEPS = np.array([0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6])
"""The AEP ladder; most levels fall inside bins, where the rules differ."""
CONFIGURATIONS = (
    {"driver": "Mode 1 volume (screening preset)", "scale": "gumbel", "bins": 20, "events_per_bin": 50},
    {"driver": "Mode 2 rainfall", "scale": "normal", "bins": 20, "events_per_bin": 50},
    {"driver": "SST parent strata (8 bins)", "scale": "normal", "bins": 8, "events_per_bin": 50},
    {"driver": "SST parent strata (20 bins)", "scale": "normal", "bins": 20, "events_per_bin": 50},
    {"driver": "SST parent strata (8 bins, 10 a bin)", "scale": "normal", "bins": 8, "events_per_bin": 10},
)
"""Each driver's bin layout between AEPs 0.99 and 1e-8 (the defaults of the stratification)."""


def replicate(rule: str, configuration: dict) -> np.ndarray:
    """Return the replications' estimates of every AEP of the ladder, shape ``(REPLICATIONS, AEPS)``."""
    strata = MagnitudeStratification(1e-8, 0.99, configuration["bins"], configuration["scale"], rule)
    strata.initialize()
    rng = np.random.default_rng(SEED)
    count = configuration["events_per_bin"]
    thresholds = 1.0 - AEPS
    estimates = np.empty((REPLICATIONS, AEPS.size))
    for r in range(REPLICATIONS):
        total = np.zeros(AEPS.size)
        for b in range(len(strata.stratification_bins)):
            probabilities, weights = strata.sample_bin(b, rng.random(count))
            total += (weights[:, None] * (probabilities[:, None] > thresholds[None, :])).sum(axis=0)
        estimates[r] = total
    return estimates


def summarize(estimates: np.ndarray) -> dict:
    """Return the relative bias, standard deviation, RMSE and bias z-score per AEP."""
    mean = estimates.mean(axis=0)
    sd = estimates.std(axis=0, ddof=1)
    bias = mean - AEPS
    sem = sd / np.sqrt(estimates.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sem > 0, bias / sem, np.where(np.abs(bias) > 1e-15 * AEPS, np.inf, 0.0))
    return {"relative_bias": (bias / AEPS).tolist(), "relative_sd": (sd / AEPS).tolist(),
            "relative_rmse": (np.sqrt(bias ** 2 + sd ** 2) / AEPS).tolist(), "bias_z": z.tolist(),
            "score": float(np.sqrt(np.mean((bias ** 2 + sd ** 2) / AEPS ** 2))),
            "biased": bool(np.any(np.abs(z) > 4.0))}


def main() -> None:
    """Run every rule on every configuration and write the receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    results = []
    for configuration in CONFIGURATIONS:
        rows = {rule: summarize(replicate(rule, configuration)) for rule in WITHIN_BIN_RULES}
        ranking = sorted(WITHIN_BIN_RULES, key=lambda rule: rows[rule]["score"])
        coded = [rule for rule in ranking if rule in CODED_WITHIN_BIN_RULES]
        results.append({**configuration, "rules": rows, "ranking": ranking, "best": ranking[0],
                        "best_unbiased": next(rule for rule in ranking if not rows[rule]["biased"]),
                        "best_coded": coded[0],
                        "best_coded_unbiased": next(rule for rule in coded if not rows[rule]["biased"])})
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
    receipt = {"script": "verification/python/within_bin_precision.py", "revision": revision,
               "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
               "replications": REPLICATIONS, "seed": SEED, "aeps": AEPS.tolist(),
               "seconds": round(time.perf_counter() - start, 1), "configurations": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8", newline="\n")
    for result in results:
        print(f"\n{result['driver']}: best {result['best']}, best unbiased {result['best_unbiased']}, "
              f"best coded unbiased {result['best_coded_unbiased']}")
        for rule in result["ranking"]:
            row = result["rules"][rule]
            worst = max(row["relative_bias"], key=abs)
            print(f"  {rule:26s} score {row['score']:.4f}  worst bias {worst:+.3f}  "
                  f"{'BIASED' if row['biased'] else ''}")


if __name__ == "__main__":
    main()
