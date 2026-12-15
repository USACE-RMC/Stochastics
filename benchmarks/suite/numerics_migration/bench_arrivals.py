"""Compare the arrivals.py SciPy primitives with their pynumerics counterparts: values and timings."""
import json
import math
import sys
import time

import numpy as np
from pynumerics.integration import integrate_adaptive_gauss_kronrod
from pynumerics.optimization import BrentSearch
from pynumerics.roots import brent_solve
from pynumerics.special import log_gamma
from scipy import integrate, optimize, special

rng = np.random.default_rng(20261111)


def median_time(f, reps):
    f()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        f()
        ts.append(time.perf_counter() - s)
    return float(np.median(ts))


def diffs(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    both = np.isfinite(a) & np.isfinite(b)
    same_nonfinite = bool(np.all((~np.isfinite(a)) == (~np.isfinite(b))))
    absd = np.abs(a[both] - b[both])
    reld = absd / np.maximum(np.abs(a[both]), np.finfo(float).tiny)
    ulps = np.abs(a[both].view(np.int64) - b[both].view(np.int64))
    return {"max_abs": float(absd.max(initial=0.0)), "max_rel": float(reld.max(initial=0.0)),
            "max_ulps": int(ulps.max(initial=0)), "bit_identical": bool(np.array_equal(a.view(np.int64), b.view(np.int64))),
            "same_nonfinite_pattern": same_nonfinite, "count": int(a.size)}


out = {}

# gammaln on the site's arguments: n + 1 for integer counts and binomial trials - n + 1.
counts = np.concatenate([np.arange(0, 200, dtype=np.float64), rng.integers(0, 100000, 300).astype(np.float64)])
x = counts + 1.0
xr = np.concatenate([x, rng.uniform(0.01, 1e4, 300)])
out["gammaln"] = {"values": diffs(special.gammaln(xr), log_gamma(xr)),
                  "time_small_array_s": {"scipy": median_time(lambda: special.gammaln(x[:50]), 2000),
                                         "pynumerics": median_time(lambda: log_gamma(x[:50]), 2000)},
                  "time_500_array_s": {"scipy": median_time(lambda: special.gammaln(xr), 2000),
                                       "pynumerics": median_time(lambda: log_gamma(xr), 500)},
                  "time_scalar_s": {"scipy": median_time(lambda: special.gammaln(7.5), 5000),
                                    "pynumerics": median_time(lambda: log_gamma(7.5), 2000)}}

# brentq: the site's increasing-root shape, f(m) = 1 - exp(-a m) - target, and an NB-type gap.
roots_s, roots_n = [], []
cases = [(float(rng.uniform(0.01, 5.0)), float(rng.uniform(0.01, 0.99))) for _ in range(300)]
for a, t in cases:
    f = (lambda a, t: (lambda m: -math.expm1(-a * m) - t))(a, t)
    hi = 1.0
    while f(hi) < 0:
        hi *= 2
    roots_s.append(optimize.brentq(f, 0.0, hi, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500))
    roots_n.append(brent_solve(f, 0.0, hi, tolerance=1e-300, max_iterations=500))
a0, t0 = cases[0]
f0 = lambda m: -math.expm1(-a0 * m) - t0  # noqa: E731
out["brentq"] = {"values": diffs(roots_s, roots_n),
                 "time_per_solve_s": {"scipy": median_time(lambda: optimize.brentq(f0, 0.0, 64.0, xtol=1e-300,
                                                                                   rtol=4 * np.finfo(float).eps,
                                                                                   maxiter=500), 500),
                                      "pynumerics": median_time(lambda: brent_solve(f0, 0.0, 64.0, tolerance=1e-300,
                                                                                    max_iterations=500), 500)}}

# quad on [0, 1] of smooth positive integrands like the site's exp(y log g(1 - t)).
q_s, q_n = [], []
for _ in range(300):
    y, c = float(rng.uniform(0.1, 20.0)), float(rng.uniform(0.1, 3.0))
    g = (lambda y, c: (lambda t: math.exp(y * math.log1p(-c * t / (1.0 + c)))))(y, c)
    q_s.append(integrate.quad(g, 0.0, 1.0, epsabs=0.0, epsrel=1e-12, limit=200)[0])
    q_n.append(integrate_adaptive_gauss_kronrod(g, 0.0, 1.0).value)
g0 = lambda t: math.exp(5.0 * math.log1p(-t / 2.0))  # noqa: E731
out["quad"] = {"values": diffs(q_s, q_n),
               "time_per_integral_s": {"scipy": median_time(lambda: integrate.quad(g0, 0.0, 1.0, epsabs=0.0,
                                                                                 epsrel=1e-12, limit=200), 500),
                                       "pynumerics": median_time(lambda: integrate_adaptive_gauss_kronrod(g0, 0.0, 1.0),
                                                                 500)}}

# bounded minimize_scalar vs BrentSearch on the site's xatol=1e-12 setting and on SciPy defaults.
m_s, m_n, m_s_def, m_n_def = [], [], [], []
for _ in range(300):
    c, s = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.1, 4.0))
    h = (lambda c, s: (lambda z: (z - c) ** 2 * s + math.cosh(z - c)))(c, s)
    m_s.append(optimize.minimize_scalar(h, bounds=(-6.0, 6.0), method="bounded", options={"xatol": 1e-12}).x)
    search = BrentSearch(h, -6.0, 6.0, relative_tolerance=math.sqrt(2.2e-16), absolute_tolerance=1e-12,
                         max_function_evaluations=500)
    m_n.append(float(search.minimize().parameters[0]))
    m_s_def.append(optimize.minimize_scalar(h, bounds=(-6.0, 6.0), method="bounded").x)
    search = BrentSearch(h, -6.0, 6.0, relative_tolerance=math.sqrt(2.2e-16), absolute_tolerance=1e-5,
                         max_function_evaluations=500)
    m_n_def.append(float(search.minimize().parameters[0]))
h0 = lambda z: (z - 0.3) ** 2 + math.cosh(z - 0.3)  # noqa: E731


def _bs():
    s = BrentSearch(h0, -6.0, 6.0, relative_tolerance=math.sqrt(2.2e-16), absolute_tolerance=1e-12,
                    max_function_evaluations=500)
    s.minimize()


out["minimize_scalar_bounded"] = {
    "values_xatol_1e-12": diffs(m_s, np.asarray(m_n, dtype=float)),
    "values_scipy_defaults": diffs(m_s_def, np.asarray(m_n_def, dtype=float)),
    "time_per_search_s": {"scipy": median_time(lambda: optimize.minimize_scalar(h0, bounds=(-6.0, 6.0), method="bounded",
                                                                                options={"xatol": 1e-12}), 300),
                          "pynumerics": median_time(_bs, 300)}}
json.dump(out, sys.stdout, indent=2)
