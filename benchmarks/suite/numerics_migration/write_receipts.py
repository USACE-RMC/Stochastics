"""Write the numerics-migration receipts from the JSON outputs of the comparison scripts beside this one.

Usage: ``python write_receipts.py <directory holding bench_arrivals.json, shadow_arrivals.json,
shadow_arrivals2.json, bench_quantiles.json and bench_wilson.json>``. The exact-measure receipt
(``numerics-migration-exact-measure-compensated.json``) was measured once and is kept as recorded.
"""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

S = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "docs" / "benchmarks" / "receipts"
utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


environment = {
    "machine": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                "cpu": platform.processor(), "logical_cpus": os.cpu_count()},
    "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
    "libraries": {name: version(name) for name in ("numpy", "scipy", "numba", "pynumerics", "hydrostochastics")},
    "revisions": {"stochastics": {"commit": commit}},
}
arrivals = json.loads((S / "bench_arrivals.json").read_text())
shadow = json.loads((S / "shadow_arrivals.json").read_text())
shadow_quad = json.loads((S / "shadow_arrivals2.json").read_text())["quad"]
quantiles = json.loads((S / "bench_quantiles.json").read_text())
wilson = json.loads((S / "bench_wilson.json").read_text())
SITE_TESTS = ["tests/transposition/test_arrivals.py", "tests/transposition/test_arrival_calibration.py",
              "tests/recipe/test_arrival_years.py"]
SHADOW_NOTE = ("Site tests run with every call shadowed: the SciPy result is returned and the pynumerics counterpart is "
               "computed beside it on the same arguments; differences and summed run times over all calls of the site "
               "tests (benchmarks/suite/numerics_migration/shadow_arrivals_plugin.py).")


def receipt(site, document):
    document = {"task": "numerics-migration", "side": site, "utc": utc, "environment": environment, **document}
    path = OUT / f"numerics-migration-{site}.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path)


receipt("arrivals-gammaln", {
    "site": "src/stochastics/transposition/arrivals.py: _negative_binomial_log_pmf and _binomial_log_pmf "
            "(scipy.special.gammaln)",
    "pynumerics_function": "pynumerics.special.log_gamma (Numerics Gamma.LogGamma)",
    "site_tests": {"tests": SITE_TESTS, "note": SHADOW_NOTE, **shadow["gammaln"]},
    "random_inputs": {"note": "n + 1 for 500 integer counts in [0, 1e5) and 300 reals in [0.01, 1e4)",
                      **arrivals["gammaln"]["values"]},
    "timing_median_s": {"before_scipy": arrivals["gammaln"]["time_500_array_s"]["scipy"],
                        "after_pynumerics": arrivals["gammaln"]["time_500_array_s"]["pynumerics"],
                        "detail": arrivals["gammaln"]},
    "stages_seconds": {"before": shadow["gammaln"]["total_time_s"]["scipy"],
                       "after": shadow["gammaln"]["total_time_s"]["pynumerics"]},
    "decision": "not swapped",
    "reason": "Not bit-identical (up to 2 ulps, max relative 4.4e-16 over 58 million site values), and 5 to 15 times "
              "slower: every call crosses into .NET, where the site calls it on small arrays inside optimizer "
              "objectives (7.7 s against 1.0 s over the site tests).",
})
receipt("arrivals-brentq", {
    "site": "src/stochastics/transposition/arrivals.py: _increasing_root, annual AEP inversion and the profile "
            "interval roots (scipy.optimize.brentq)",
    "pynumerics_function": "pynumerics.roots.brent_solve (Numerics Brent.Solve), tolerance = xtol, max_iterations = maxiter",
    "site_tests": {"tests": SITE_TESTS, "note": SHADOW_NOTE, **shadow["brentq"]},
    "random_inputs": {"note": "300 roots of 1 - exp(-a m) = t, a in [0.01, 5], t in [0.01, 0.99], the site's "
                              "xtol=1e-300 and rtol=4 eps", **arrivals["brentq"]["values"]},
    "timing_median_s": {"before_scipy": arrivals["brentq"]["time_per_solve_s"]["scipy"],
                        "after_pynumerics": arrivals["brentq"]["time_per_solve_s"]["pynumerics"]},
    "stages_seconds": {"before": shadow["brentq"]["total_time_s"]["scipy"],
                       "after": shadow["brentq"]["total_time_s"]["pynumerics"]},
    "decision": "not swapped",
    "reason": "Bit-identical on every site call and random input, but slower: each objective evaluation is a Python "
              "callback from .NET (1.9 times per isolated solve; 3.5 s against 3.1 s over the site tests).",
})
receipt("arrivals-quad", {
    "site": "src/stochastics/transposition/arrivals.py: expected_ceiling and beta_ceiling_mean (scipy.integrate.quad)",
    "pynumerics_function": "pynumerics.integration.integrate_adaptive_gauss_kronrod (Numerics AdaptiveGaussKronrod, "
                           "G10K21); relative_tolerance = epsrel, absolute_tolerance = max(epsabs, 1e-15) because "
                           "Numerics refuses an absolute tolerance below 1e-15 and the site passes epsabs=0",
    "site_tests": {"tests": SITE_TESTS, "note": SHADOW_NOTE, **shadow_quad},
    "random_inputs": {"note": "300 integrals on [0, 1] of exp(y log1p(-c t / (1 + c))), y in [0.1, 20], c in "
                              "[0.1, 3]", **arrivals["quad"]["values"]},
    "timing_median_s": {"before_scipy": arrivals["quad"]["time_per_integral_s"]["scipy"],
                        "after_pynumerics": arrivals["quad"]["time_per_integral_s"]["pynumerics"]},
    "stages_seconds": {"before": shadow_quad["total_time_s"]["scipy"], "after": shadow_quad["total_time_s"]["pynumerics"]},
    "decision": "not swapped",
    "reason": "Not bit-identical (relative 7e-14 on the site tests, a different rule and partition), the site's "
              "epsabs=0 is refused by Numerics, and 4 to 15 times slower through the per-point callback.",
})
receipt("arrivals-minimize-scalar", {
    "site": "src/stochastics/transposition/arrivals.py: negative-binomial shape profiles and the bounded searches "
            "(scipy.optimize.minimize_scalar, method='bounded')",
    "pynumerics_function": "pynumerics.optimization.BrentSearch with relative_tolerance=sqrt(2.2e-16), "
                           "absolute_tolerance=xatol, max_function_evaluations=500 (SciPy's bounded settings)",
    "site_tests": {"tests": SITE_TESTS, "note": SHADOW_NOTE, **shadow["minimize_scalar"]},
    "random_inputs": {"note": "300 minima of s (z - c)^2 + cosh(z - c) on [-6, 6] at xatol 1e-12",
                      "xatol_1e-12": arrivals["minimize_scalar_bounded"]["values_xatol_1e-12"],
                      "scipy_defaults": arrivals["minimize_scalar_bounded"]["values_scipy_defaults"]},
    "timing_median_s": {"before_scipy": arrivals["minimize_scalar_bounded"]["time_per_search_s"]["scipy"],
                        "after_pynumerics": arrivals["minimize_scalar_bounded"]["time_per_search_s"]["pynumerics"]},
    "stages_seconds": {"before": shadow["minimize_scalar"]["total_time_s"]["scipy"],
                       "after": shadow["minimize_scalar"]["total_time_s"]["pynumerics"]},
    "decision": "not swapped",
    "reason": "Bit-identical (x and objective) on every site call and random input, but slower through the "
              "per-evaluation callback (10.7 s against 8.0 s over the site tests; 1.4 times per isolated search).",
    "raw_rng_sites_not_changed": ["arrivals.py:2536 (bootstrap_arrival_model draws)",
                                  "arrivals.py:2601 (iid-mark test draws)"],
})
receipt("quantiles", {
    "site": "numpy median/quantile in src/stochastics/gridded/products.py (lines 864, 866, 898: the stormstats "
            "comparison median and 95th percentile and the ranked offset median, written as fixed text), "
            "src/stochastics/recipe/ic_diagnostics.py (lines 234, 236, 245: np.median of block weights and "
            "calibrations); src/stochastics/gridded/scan.py holds no quantile",
    "conventions": {"products.py": "numpy method='linear' (Hyndman-Fan type 7)",
                    "ic_diagnostics.py": "np.median, type 7 (the average of the two middle values for even n); "
                                         "its null band at line 419 already calls pynumerics.statistics.percentile",
                    "pynumerics": "pynumerics.statistics.percentile (Statistics.Percentile, Type 7, position (n-1)k)"},
    "pynumerics_function": "pynumerics.statistics.percentile",
    "random_inputs": {"note": "40 samples at each of 10 sizes (1 to 1000), 30 % rounded to one decimal for ties",
                      "median": quantiles["median_k0.5"], "quantile_0.95": quantiles["quantile_k0.95"]},
    "timing_median_s": quantiles["time_s"],
    "decision": "not swapped",
    "reason": "The plotting-position convention matches (type 7) but the interpolation arithmetic does not: up to "
              "16 ulps at the median and 128 ulps at 0.95 (numpy's lerp and middle-pair mean against Numerics' "
              "position formula), so text the product pins could move; and slower (1.4 times on 100 values, 9 times "
              "on 10,000).",
})
receipt("knowledge-wilson", {
    "site": "src/stochastics/knowledge/sources.py: wilson_score_interval",
    "pynumerics_function": "pynumerics.statistics.wilson_score_interval (Statistics.WilsonScoreInterval)",
    "status": "already swapped; this receipt checks it against the Python transcription it replaced",
    "random_inputs": {"note": "26 month-count cases at levels 0.90 and 0.95 plus 400 random (successes, trials, "
                              "level)", "count": wilson["count"], "bit_identical": wilson["bit_identical"],
                      "max_abs": wilson["max_abs"], "max_rel": wilson["max_rel"]},
    "timing_median_s": {"before_python_transcription": wilson["time_s"]["python_transcription"],
                        "after_pynumerics": wilson["time_s"]["pynumerics"]},
    "decision": "swapped (kept)",
    "reason": "Bit-identical to the transcription, and 4.7 times faster per interval.",
})
sys.exit(0)
