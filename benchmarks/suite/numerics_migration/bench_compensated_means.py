"""The jackknife and fitted-parent compensated means: the Python ``add_compensated`` loop against RMC.Numerics.

The sites (``uncertainty/jackknife.py``: the circular-jackknife log mean and squared deviations and the depth-influence
mean; ``uncertainty/fitted_parent.py``: ``FittedRainfallParentRefit.mean_annual_cdf``) each add ``m`` terms in a Python
classic-Kahan loop for one quantile at a time. The candidate is ``pynumerics.mathematics.compensated_sum(kahan=True)``
(``Tools.CompensatedSum``, the classic Kahan steps) over the list of the same terms.

Run from the repository with the package installed: ``python benchmarks/suite/numerics_migration/bench_compensated_means.py
> bench_compensated_means.json``.
"""
import json
import math
import sys
import time

import numpy as np
from pynumerics.mathematics import compensated_sum

from stochastics.uncertainty.exact_curve import add_compensated


def loop_mean(values, m):
    """The sites' loop: ``mean += value / m`` by classic Kahan steps."""
    total = correction = 0.0
    for value in values:
        total, correction = add_compensated(total, correction, value / m)
    return total


def net_mean(values, m):
    """The candidate: the same terms summed by ``Tools.CompensatedSum`` with classic Kahan steps."""
    return compensated_sum([value / m for value in values], kahan=True)


def loop_log_mean(values, m):
    """The circular-jackknife loop: ``mean += log(value) / m``."""
    total = correction = 0.0
    for value in values:
        total, correction = add_compensated(total, correction, math.log(value) / m)
    return total


def net_log_mean(values, m):
    """The candidate for the circular-jackknife log mean."""
    return compensated_sum([math.log(value) / m for value in values], kahan=True)


rng = np.random.default_rng(11)
cases = mismatches = 0
max_abs = 0.0
for m in (1, 2, 3, 5, 10, 20, 50, 100, 500, 5000):
    for _ in range(200 if m < 500 else 20):
        values = [float(v) for v in rng.random(m) * 10.0 ** rng.integers(-8, 4, m)]
        for loop, net in ((loop_mean, net_mean), (loop_log_mean, net_log_mean)):
            a, b = loop(values, m), net(values, m)
            cases += 1
            if math.copysign(1.0, a) != math.copysign(1.0, b) or np.float64(a).tobytes() != np.float64(b).tobytes():
                mismatches += 1
                max_abs = max(max_abs, abs(a - b))


def median_time(f, reps):
    f()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        f()
        ts.append(time.perf_counter() - s)
    return float(np.median(ts))


timing = {}
for m in (5, 20, 50, 100, 200, 500, 1000, 5000):
    values = [float(v) for v in rng.random(m) + 0.5]
    reps = 3000 if m <= 200 else 300
    timing[str(m)] = {"before": median_time(lambda: loop_log_mean(values, m), reps),
                      "after": median_time(lambda: net_log_mean(values, m), reps)}
json.dump({"random_inputs": {"note": "m terms (1 to 5,000) over 12 decades, the plain and the log mean",
                             "cases": cases, "mismatches": mismatches, "bit_identical": mismatches == 0,
                             "max_abs": max_abs},
           "timing_median_s_by_terms": timing}, sys.stdout, indent=2)
