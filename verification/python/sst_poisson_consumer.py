"""Independent compound-Poisson reference and external event-product consumer.

Run with --output receipt.json. No .NET numerical implementation
is used for the reference. The NumPy consumer is the code under verification.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from stochastics.sampling.annual import accumulate_years, estimate_exceedance


def verify(year_count=300_000, seed=913572):
    """Verify all-event weights, conditional wind marks and one annual capacity."""
    rng = np.random.default_rng(seed)
    rate, p, q = 2., .1, .5
    counts = rng.poisson(rate, year_count)
    high = rng.random(counts.sum()) < q
    weights = np.where(high, p/q, (1-p)/(1-q))
    # Capacity occurs once per year, including zero-event years. Wind is an
    # independent event mark conditional on magnitude class, with nominal law.
    capacity_failed = rng.random(year_count) < .6
    wind = rng.random(len(high)) < np.where(high, .7, .2)
    failure = high & wind & np.repeat(capacity_failed, counts)
    years = accumulate_years(counts, high.astype(float), np.log(weights), event_failures=failure)
    result = estimate_exceedance(years, [.5])
    truth = -math.expm1(-rate*p)
    r2 = p*p/q + (1-p)**2/(1-q)
    year_moment2 = math.exp(rate*(r2-1))
    hit_moment2 = year_moment2 * -math.expm1(-rate*p*p/q)
    se = math.sqrt((hit_moment2-truth*truth)/year_count)
    annual_weights = np.exp(years["log_weight"])
    failure_terms = annual_weights * years["failure"]
    failure_truth = .6 * -math.expm1(-rate*p*.7)
    failure_se = failure_terms.std(ddof=1)/math.sqrt(year_count)
    moment4 = math.exp(rate*(p**4/q**3+(1-p)**4/(1-q)**3-1))
    checks = {"aep": abs(result["ordinary_is"][0]-truth) <= 6*se,
        "mean_weight": abs(annual_weights.mean()-1) <= 6*math.sqrt((year_moment2-1)/year_count),
        "second_moment": abs(np.mean(annual_weights**2)-year_moment2) <= 6*math.sqrt((moment4-year_moment2**2)/year_count),
        "failure": abs(failure_terms.mean()-failure_truth) <= 6*failure_se,
        "empty_years": bool(np.all(annual_weights[counts == 0] == 1))}
    wrong_unit = float(np.mean(years["maximum"] > .5))
    wrong_max_only = float(np.mean(np.where(years["maximum"] > .5, p/q, (1-p)/(1-q)) * (years["maximum"] > .5)))
    checks["detect_unit_weights"] = abs(wrong_unit-truth) > 10*se
    checks["detect_max_only"] = abs(wrong_max_only-truth) > 10*se
    assert all(checks.values()), checks
    return {"seed": seed, "years": year_count, "events": int(counts.sum()), "lambda": rate,
        "nominal_event_probability": p, "proposal_event_probability": q, "aep_truth": truth,
        "ordinary_is": float(result["ordinary_is"][0]), "analytic_standard_error": se,
        "self_normalized_is": float(result["self_normalized_is"][0]), "mean_annual_weight": float(annual_weights.mean()),
        "annual_second_moment_truth": year_moment2, "annual_second_moment": float(np.mean(annual_weights**2)),
        "event_ess": float(weights.sum()**2/np.dot(weights,weights)), "year_ess": result["year_ess"],
        "conditional_wind_annual_capacity_failure_truth": failure_truth, "failure_estimate": float(failure_terms.mean()),
        "wrong_unit_weight_estimate": wrong_unit, "wrong_unit_weight_truth": -math.expm1(-rate*q),
        "wrong_max_event_only_estimate": wrong_max_only, "tolerance": "six predeclared Monte Carlo standard errors",
        "uncertainty_scope": "fixed parent; independent simulation years; no fit/epistemic uncertainty", "checks": {k:bool(v) for k,v in checks.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify()
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__": main()
