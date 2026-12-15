"""Write the numerics-migration receipts of the internal pass (compensated means, region quantiles and L-moments, uq survey).

Usage: ``python write_receipts_internal.py <directory holding bench_compensated_means.json and bench_region.json>``.
The JSON inputs come from ``bench_compensated_means.py`` and ``bench_region.py`` beside this script.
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
means = json.loads((S / "bench_compensated_means.json").read_text())
region = json.loads((S / "bench_region.json").read_text())


def receipt(site, document):
    document = {"task": "numerics-migration", "side": site, "utc": utc, "environment": environment, **document}
    path = OUT / f"numerics-migration-{site}.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path)


receipt("compensated-means", {
    "site": "src/stochastics/uncertainty/jackknife.py (the circular-jackknife log mean and squared deviations, the "
            "depth-influence mean), src/stochastics/uncertainty/fitted_parent.py "
            "(FittedRainfallParentRefit.mean_annual_cdf) and src/stochastics/postprocess/uncertainty/jackknife.py "
            "(the delete-one influence mean): scalar add_compensated loops, one per ordinate",
    "pynumerics_function": "pynumerics.mathematics.compensated_sum(kahan=True) (Tools.CompensatedSum with the "
                           "classic Kahan steps) over the list of the same terms",
    "algorithm": "The sites' add_compensated is the classic Kahan step a = v - c; f = t + a; c = (f - t) - a; t = f, "
                 "which kahan=True reproduces; the default (Neumaier) is a different algorithm and would move values.",
    "random_inputs": means["random_inputs"],
    "timing_median_s_by_terms": means["timing_median_s_by_terms"],
    "decision": "not swapped",
    "reason": "Bit-identical, but slower below about 150 terms (11.6 times at 5 terms, 2.0 times at 50) because each "
              "ordinate crosses into .NET once; the jackknife sums run over the deletions (one per complete year, "
              "tens of terms) and the fitted-parent and influence means over worlds or years, where the term "
              "evaluations (annual_cdf, log) cost far more than the sum. A length threshold as in exact_curve would "
              "save microseconds per ordinate for a second code path.",
})
receipt("region-quantiles", {
    "site": "src/stochastics/domain/grow/build.py (np.nanmedian line 333, np.quantile lines 397, 473, 474), "
            "src/stochastics/domain/grow/crossing.py (_quantiles: np.nanquantile along axis 0, line 121), "
            "src/stochastics/domain/grow/scan.py (np.nanmedian lines 371, 373, np.quantile lines 414, 419)",
    "conventions": {"numpy": "method='linear' (Hyndman-Fan type 7), NaN-ignoring forms drop non-finite entries",
                    "pynumerics": "percentile (Statistics.Percentile, type 7, position (n-1)k) and column_percentiles "
                                  "(finite entries per column)"},
    "pynumerics_function": "pynumerics.statistics.percentile, pynumerics.statistics.column_percentiles",
    "random_inputs": {"note": "one-sample: 9 sizes (1 to 5,000) x 40 gamma samples at k 0.05/0.5/0.95/0.99 and the "
                              "NaN-dropped median; columns: 4 shapes (5x3 to 1000x25) x 10 lognormal tables with 10 % "
                              "NaN at 0.05/0.5/0.95", **region["quantiles"]},
    "timing_median_s": region["quantile_time_s"],
    "decision": "not swapped",
    "reason": "The convention matches (type 7) but the arithmetic does not: 1 ulp at 51 of 1,794 one-sample and 18 of "
              "2,640 column values. The crossing band edges are reported in every BandTest and decide joins at their "
              "edges, and the build quantiles are the reported sector edges (sampling_km, envelope_km) and parent "
              "bands (pot_90, ams_90) of a domain build, so the swap would move reported GROW results. The one-sample percentile is also 1.6 times slower; the column form is 6.9 times "
              "faster, but the call is milliseconds per band beside the null worlds it summarizes.",
})
receipt("region-lmoments", {
    "site": "src/stochastics/domain/grow/exceedances.py: lmoments_padded (l1, l2, l3 along the last axis of a NaN-padded "
            "array, unbiased probability-weighted moments with each row's own count), used by exceedances.py and "
            "region/build.py",
    "pynumerics_function": "pynumerics.statistics.column_linear_moments (Statistics.ColumnLinearMoments: l1, l2, t3, "
                           "t4 per column over its finite entries; l3 read as t3 * l2)",
    "random_inputs": {"note": "4 shapes (10x4 to 200x2000) x 5 gamma tables with 30 % NaN, one row with three values",
                      **region["lmoments"]},
    "timing_median_s": region["lmoment_time_s"],
    "decision": "not swapped",
    "reason": "Not bit-identical (up to 14 ulps in l1, 50 in l2 and 338 in l3 read through t3), and the semantics "
              "differ: Numerics returns NaN for a column with fewer than four finite values where the site keeps l1 "
              "and l2 from one and two values, and returns t3 rather than l3. Numerics is 1.8 times faster on a "
              "200 x 2000 table, which does not outweigh moving the region attributes.",
})
receipt("uq-survey", {
    "site": "src/stochastics/uncertainty/uq.py",
    "survey": {
        "already_numerics": "column_percentiles and column_means (bootstrap summaries, line 465-466), "
                            "effective_sample_size (Kish ESS, line 213)",
        "remaining_numpy": "np.unique/np.isin/np.bincount (year bookkeeping and multiplicities), np.sum of rates and "
                           "weighted rates (lines 314, 323, 335, 345, 350), np.dot as the all-zero guard before the ESS "
                           "(line 211), np.divide of stratum sums",
        "random_draws": "the year-block draws already take the PCG64 stream UQPreview:YearBlocks (line 183), "
                        "registered in stochastics.streams",
    },
    "pynumerics_function": "none applicable",
    "decision": "not swapped",
    "reason": "The bookkeeping calls have no Numerics counterpart. The np.sum reductions are NumPy's pairwise sums; "
              "Numerics sum_values and compensated_sum add in a different order and would move the event weights "
              "and rates the routed-response preview reports. The zero guard decides only whether every weight is "
              "zero.",
})
sys.exit(0)
