"""numpy median/quantile (linear, Hyndman-Fan type 7) against pynumerics.statistics.percentile (Type 7)."""
import json
import sys
import time

import numpy as np
from pynumerics.statistics import percentile

rng = np.random.default_rng(7)


def median_time(f, reps=500):
    f()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        f()
        ts.append(time.perf_counter() - s)
    return float(np.median(ts))


def compare(k, sizes):
    a, b = [], []
    for n in sizes:
        for _ in range(40):
            x = rng.standard_normal(n) * 10.0 ** rng.integers(-3, 4)
            if rng.random() < 0.3:
                x = np.round(x, 1)  # ties
            a.append(float(np.median(x)) if k == 0.5 else float(np.quantile(x, k)))
            b.append(float(percentile(x, k)))
    a, b = np.array(a), np.array(b)
    absd = np.abs(a - b)
    rel = absd / np.maximum(np.abs(a), np.finfo(float).tiny)
    return {"count": int(a.size), "bit_identical": bool(np.array_equal(a.view(np.int64), b.view(np.int64))),
            "mismatches": int(np.sum(a.view(np.int64) != b.view(np.int64))),
            "max_abs": float(absd.max()), "max_rel": float(rel.max()),
            "max_ulps": int(np.abs(a.view(np.int64) - b.view(np.int64)).max())}


sizes = [1, 2, 3, 4, 5, 10, 11, 50, 101, 1000]
x100 = rng.standard_normal(100)
x10k = rng.standard_normal(10000)
out = {"median_k0.5": compare(0.5, sizes), "quantile_k0.95": compare(0.95, sizes),
       "time_s": {"numpy_median_100": median_time(lambda: np.median(x100)),
                  "pynumerics_median_100": median_time(lambda: percentile(x100, 0.5)),
                  "numpy_quantile95_10000": median_time(lambda: np.quantile(x10k, 0.95)),
                  "pynumerics_quantile95_10000": median_time(lambda: percentile(x10k, 0.95))}}
json.dump(out, sys.stdout, indent=2)
