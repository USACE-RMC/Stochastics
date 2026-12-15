"""The Wilson interval: the earlier Python transcription against pynumerics.statistics.wilson_score_interval."""
import json
import math
import sys
import time

import numpy as np
from pynumerics.distributions import Normal
from pynumerics.statistics import wilson_score_interval

rng = np.random.default_rng(11)
_Z = {}


def transcription(successes, trials, level):
    """The function body before the swap to pynumerics (z from Numerics Normal.InverseCDF, engine operation order)."""
    z = float(Normal(0.0, 1.0).inverse_cdf(0.5 + level / 2.0))
    p_hat = successes / trials
    z_squared_over_n = z * z / trials
    denominator = 1.0 + z_squared_over_n
    center = (p_hat + z_squared_over_n / 2.0) / denominator
    half_width = z * math.sqrt(p_hat * (1.0 - p_hat) / trials + z_squared_over_n / (4.0 * trials)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


cases = []
for level in (0.9, 0.95):
    for s in range(0, 13):
        cases.append((float(s), 12.0, level))
for _ in range(400):
    n = float(rng.integers(1, 5000))
    cases.append((float(rng.integers(0, int(n) + 1)), n, float(rng.uniform(0.5, 0.999))))
a = np.array([transcription(*c) for c in cases])
b = np.array([wilson_score_interval(*c) for c in cases])
absd = np.abs(a - b)
rel = absd / np.maximum(np.abs(a), np.finfo(float).tiny)


def median_time(f, reps=2000):
    f()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        f()
        ts.append(time.perf_counter() - s)
    return float(np.median(ts))


json.dump({"count": len(cases), "bit_identical": bool(np.array_equal(a.view(np.int64), b.view(np.int64))),
           "max_abs": float(absd.max()), "max_rel": float(rel.max()),
           "time_s": {"python_transcription": median_time(lambda: transcription(7.0, 120.0, 0.95)),
                      "pynumerics": median_time(lambda: wilson_score_interval(7.0, 120.0, 0.95))}},
          sys.stdout, indent=2)
