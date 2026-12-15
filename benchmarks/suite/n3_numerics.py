"""N3: the hot paths that call RMC.Numerics, timed before and after the Numerics swap.

The Numerics swap replaced the package's Python twins of RMC.Numerics with calls into
``Numerics.dll`` through ``pynumerics``. This script times the workloads whose speed the twins
set, on public entry points that exist on both sides of the swap, so one script measures both:

1. ``frequency_curve_linked_lhs``: a 10,000-set GEV curve estimate at the defaults (linked
   asymptotic normal, Latin hypercube; 2-3 s on the Python reproductions);
2. ``frequency_curve_plain``: the same with plain simple-random draws;
3. ``sampler_sets``: a 10,000-set ``ParameterSampler`` built and mapped to 20 record lengths;
4. ``record_length_solve``: the Blakely 72-hour width-matching solve at 10,000 sets;
5. ``expected_curve``: the expected curve at 10,000 sets;
6. ``fit_gev``: the Blakely 72-hour quantile fit, 50 repeats;
7. ``stratification``: a 20-bin magnitude stratification initialized and sampled 50 rows per bin,
   100 repeats;
8. the test modules whose kernels call Numerics (``tests_<group>``), each in a fresh pytest process
   (collection and imports included; the module's own work dominates).

Every stage runs in this one process after a warm-up call that loads the .NET runtime (after the
swap) or imports the twins (before), so the numbers are steady state. The receipt records the
medians of ``--repeats`` runs per stage and digests of the curve outputs, which must agree before
and after the swap.

Run from the repository root: ``python benchmarks/suite/n3_numerics.py --label before``.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import REPOSITORY, write_receipt  # noqa: E402

FIXTURE = REPOSITORY / "tests" / "frequency" / "assets" / "blakely_atlas14_current.ddf.csv"
GROUPS = {"frequency": "tests/frequency/test_curve.py", "samplers": "tests/sampling/test_events.py",
          "designs": "tests/transposition/test_designs.py", "analyzer": "tests/transposition/test_analyzer.py",
          "uncertainty": "tests/uncertainty/test_exact_curve.py"}


def _digest(array) -> str:
    """Return the SHA-256 of an array's little-endian float64 bytes."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def _blakely() -> tuple[list[float], list[float], list[float], list[float]]:
    """Read the 72-hour rows of the Blakely Atlas 14 table: AEPs, means, lower and upper bounds."""
    header = None
    rows = []
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if header is None:
            header = cells
            continue
        rows.append(dict(zip(header, cells)))
    rows = [row for row in rows if float(row["duration_hours"]) == 72.0]
    return ([float(r["aep"]) for r in rows], [float(r["mean"]) for r in rows],
            [float(r["lower"]) for r in rows], [float(r["upper"]) for r in rows])


def _time(function, repeats: int) -> tuple[float, object]:
    """Return the median wall time of ``repeats`` calls and the last result."""
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--label", required=True, help="Receipt side label, for example before or after.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    from stochastics.frequency.curve import FrequencyCurve
    from stochastics.frequency.enums import DepthBasis, FrequencyVariable, UnitSystem
    from stochastics.frequency.expected import expected_curve
    from stochastics.frequency.fit import fit_gev_to_quantiles
    from stochastics.frequency.record_length import EquivalentRecordLengthOptions, solve_equivalent_record_length
    from stochastics.frequency.sampler import ParameterSampler
    from pynumerics.distributions import GeneralizedExtremeValue
    from stochastics.sampling.stratify import MagnitudeStratification

    aeps, means, lower, upper = _blakely()
    stages: dict[str, float] = {}
    checks: dict[str, str] = {}

    def curve(method: str, design: str) -> FrequencyCurve:
        c = FrequencyCurve.from_distribution(GeneralizedExtremeValue(4.8294, 1.2409, -0.1136),
                                             FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0,
                                             DepthBasis.POINT)
        c.is_uncertain = True
        c.method = method
        c.draw_design = design
        c.effective_record_length = 121.4
        c.realizations = 10000
        c.prng_seed = 12345
        c.estimate()
        return c

    curve("LinkedAsymptoticNormal", "LatinHypercube")  # warm-up: runtime load and imports
    for name, method, design in (("frequency_curve_linked_lhs", "LinkedAsymptoticNormal", "LatinHypercube"),
                                 ("frequency_curve_plain", "AsymptoticNormal", "SimpleRandom")):
        stages[name], result = _time(lambda m=method, d=design: curve(m, d), args.repeats)
        checks[name] = _digest(result.results.mean_curve)

    parent = GeneralizedExtremeValue(4.8294, 1.2409, -0.1136)

    def sampler_sets():
        sampler = ParameterSampler("AsymptoticNormal", "SimpleRandom", parent, 10000, 12345)
        return [sampler.sets(n) for n in np.geomspace(10.0, 5000.0, 20)]

    stages["sampler_sets"], sets = _time(sampler_sets, args.repeats)
    checks["sampler_sets"] = _digest(np.concatenate(sets))

    fit = fit_gev_to_quantiles(aeps, means)
    stages["record_length_solve"], solved = _time(
        lambda: solve_equivalent_record_length(fit.distribution, aeps, lower, upper,
                                               EquivalentRecordLengthOptions(realizations=10000)), args.repeats)
    checks["record_length_solve"] = _digest([solved.record_length, solved.achieved_width])
    stages["expected_curve"], expected = _time(lambda: expected_curve(fit.distribution, 121.4, 10000, 12345),
                                               args.repeats)
    checks["expected_curve"] = _digest(expected.mean_depths)
    stages["fit_gev"], fitted = _time(lambda: [fit_gev_to_quantiles(aeps, means) for _ in range(50)], args.repeats)
    checks["fit_gev"] = _digest([fitted[-1].xi, fitted[-1].alpha, fitted[-1].kappa])

    uniforms = np.linspace(0.01, 0.99, 50)

    def stratify():
        out = []
        for _ in range(100):
            strata = MagnitudeStratification(1e-8, 0.99, 20, rule="uniform_in_variate")
            strata.initialize()
            out.extend(strata.sample_bin(b, uniforms)[0] for b in range(20))
        return out

    stages["stratification"], drawn = _time(stratify, args.repeats)
    checks["stratification"] = _digest(np.concatenate(drawn[-20:]))

    if not args.skip_tests:
        for group, module in GROUPS.items():
            start = time.perf_counter()
            subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            module], cwd=REPOSITORY, check=True, capture_output=True)
            stages[f"tests_{group}"] = time.perf_counter() - start

    for name, seconds in stages.items():
        print(f"{name:32s} {seconds:9.3f} s")
    path = write_receipt("n3-numerics", args.label, {"label": args.label, "repeats": args.repeats,
                                                      "stages_seconds": stages, "checks": checks},
                         {"stochastics": REPOSITORY})
    print(path)


if __name__ == "__main__":
    main()
