"""Pytest plugin: shadow the SciPy calls of stochastics.transposition.arrivals with pynumerics, recording differences.

The SciPy result is returned, so the tests run unchanged; each call also runs the pynumerics counterpart and the
two results and run times are recorded, written to SHADOW_OUT at the end of the session. Usage, from the
repository: ``PYTHONPATH=benchmarks/suite/numerics_migration SHADOW_OUT=shadow_arrivals.json python -m pytest -o
addopts= -p shadow_arrivals_plugin tests/transposition/test_arrivals.py
tests/transposition/test_arrival_calibration.py tests/recipe/test_arrival_years.py``.
"""
import json
import math
import os
import time
import types

import numpy as np
from scipy import integrate, optimize, special

RECORD = {"gammaln": [], "brentq": [], "quad": [], "minimize_scalar": []}
TIMES = {key: [0.0, 0.0, 0] for key in RECORD}


def _timed(f, *a, **k):
    s = time.perf_counter()
    r = f(*a, **k)
    return r, time.perf_counter() - s


def _gammaln(x, *a, **k):
    from pynumerics.special import log_gamma
    r, ts = _timed(special.gammaln, x, *a, **k)
    n, tn = _timed(log_gamma, x)
    RECORD["gammaln"].append((np.asarray(r, dtype=float).ravel().tolist(), np.asarray(n, dtype=float).ravel().tolist()))
    TIMES["gammaln"][0] += ts
    TIMES["gammaln"][1] += tn
    TIMES["gammaln"][2] += 1
    return r


def _brentq(f, a, b, xtol=2e-12, rtol=8.881784197001252e-16, maxiter=100, **k):
    from pynumerics.roots import brent_solve
    r, ts = _timed(optimize.brentq, f, a, b, xtol=xtol, rtol=rtol, maxiter=maxiter, **k)
    try:
        n, tn = _timed(brent_solve, f, a, b, tolerance=xtol, max_iterations=maxiter)
    except Exception as error:  # noqa: BLE001
        n, tn = float("nan"), 0.0
        RECORD.setdefault("brentq_errors", []).append(repr(error))
    RECORD["brentq"].append(([float(r)], [float(n)]))
    TIMES["brentq"][0] += ts
    TIMES["brentq"][1] += tn
    TIMES["brentq"][2] += 1
    return r


def _quad(f, a, b, epsabs=1.49e-8, epsrel=1.49e-8, limit=50, **k):
    from pynumerics.integration import integrate_adaptive_gauss_kronrod
    r, ts = _timed(integrate.quad, f, a, b, epsabs=epsabs, epsrel=epsrel, limit=limit, **k)
    try:
        n, tn = _timed(integrate_adaptive_gauss_kronrod, f, a, b, relative_tolerance=epsrel,
                       absolute_tolerance=max(epsabs, 1e-15))
        n = n.value
    except Exception as error:  # noqa: BLE001
        n, tn = float("nan"), 0.0
        RECORD.setdefault("quad_errors", []).append(repr(error))
    RECORD["quad"].append(([float(r[0])], [float(n)]))
    TIMES["quad"][0] += ts
    TIMES["quad"][1] += tn
    TIMES["quad"][2] += 1
    return r


def _minimize_scalar(fun, bounds=None, method=None, options=None, **k):
    from pynumerics.optimization import BrentSearch
    r, ts = _timed(optimize.minimize_scalar, fun, bounds=bounds, method=method, options=options, **k)
    xatol = (options or {}).get("xatol", 1e-5)

    def run():
        s = BrentSearch(fun, bounds[0], bounds[1], relative_tolerance=math.sqrt(2.2e-16), absolute_tolerance=xatol,
                        max_function_evaluations=500)
        return s.minimize()
    try:
        n, tn = _timed(run)
        nx, nf = float(n.parameters[0]), float(n.value)
    except Exception as error:  # noqa: BLE001
        nx, nf, tn = float("nan"), float("nan"), 0.0
        RECORD.setdefault("minimize_errors", []).append(repr(error))
    RECORD["minimize_scalar"].append(([float(r.x), float(r.fun)], [nx, nf]))
    TIMES["minimize_scalar"][0] += ts
    TIMES["minimize_scalar"][1] += tn
    TIMES["minimize_scalar"][2] += 1
    return r


def pytest_configure(config):
    from stochastics.transposition import arrivals
    arrivals.special = types.SimpleNamespace(gammaln=_gammaln, xlogy=special.xlogy, xlog1py=special.xlog1py)
    arrivals.optimize = types.SimpleNamespace(brentq=_brentq, minimize_scalar=_minimize_scalar)
    arrivals.integrate = types.SimpleNamespace(quad=_quad)


def pytest_sessionfinish(session, exitstatus):
    summary = {}
    for key, rows in RECORD.items():
        if key.endswith("errors"):
            summary[key] = rows[:5] + ([f"... {len(rows)} in all"] if len(rows) > 5 else [])
            continue
        a = np.array([v for s, _ in rows for v in s], dtype=float)
        b = np.array([v for _, n in rows for v in n], dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        absd = np.abs(a[both] - b[both])
        rel = absd / np.maximum(np.abs(a[both]), np.finfo(float).tiny)
        summary[key] = {"calls": len(rows), "values": int(a.size),
                        "bit_identical": bool(np.array_equal(a.view(np.int64), b.view(np.int64))),
                        "max_abs": float(absd.max(initial=0.0)), "max_rel": float(rel.max(initial=0.0)),
                        "nonfinite_mismatch": int(np.sum(np.isfinite(a) != np.isfinite(b))),
                        "total_time_s": {"scipy": TIMES[key][0], "pynumerics": TIMES[key][1]}}
    with open(os.environ["SHADOW_OUT"], "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
