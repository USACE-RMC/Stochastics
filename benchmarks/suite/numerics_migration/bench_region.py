"""The region package's NumPy quantiles and padded L-moments against their RMC.Numerics counterparts.

Quantile sites (all NumPy ``method="linear"``, Hyndman-Fan type 7): ``region/build.py`` (``np.nanmedian`` of the
regional lengths, ``np.quantile`` of the band summaries at 0.05/0.5/0.95 and of the parent growth curves along axis 0),
``region/crossing.py`` (``np.nanquantile`` along axis 0) and ``region/scan.py`` (``np.nanmedian`` of the site
parameters, ``np.quantile`` of widths at 0.95 and of the null maxima at ``1 - alpha``). Candidates:
``pynumerics.statistics.percentile`` (one sample) and ``column_percentiles`` (per column, finite entries).

L-moment site: ``region/exceedances.py`` ``lmoments_padded`` (``l1, l2, l3`` along the last axis of a NaN-padded array,
any finite count). Candidate: ``pynumerics.statistics.column_linear_moments`` (``l1, l2, t3, t4`` per column, NaN for
fewer than four finite entries), ``l3`` read as ``t3 * l2``.

Run from the repository with the package installed: ``python benchmarks/suite/numerics_migration/bench_region.py
> bench_region.json``.
"""
import json
import sys
import time

import numpy as np
from pynumerics.statistics import column_linear_moments, column_percentiles, percentile

from stochastics.domain.grow.exceedances import lmoments_padded

rng = np.random.default_rng(17)


def median_time(f, reps):
    f()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        f()
        ts.append(time.perf_counter() - s)
    return float(np.median(ts))


def diff(a, b):
    """Bitwise comparison of two equal-shape float arrays (NaN equal to NaN)."""
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    both_nan = np.isnan(a) & np.isnan(b)
    same = (a.view(np.int64) == b.view(np.int64)) | both_nan
    finite = np.isfinite(a) & np.isfinite(b)
    absd = np.abs(a - b)[finite]
    rel = absd / np.maximum(np.abs(a[finite]), np.finfo(float).tiny)
    nan_disagree = int(np.sum(np.isnan(a) != np.isnan(b)))
    return {"count": int(a.size), "mismatches": int(np.sum(~same)), "bit_identical": bool(same.all()),
            "nan_pattern_disagreements": nan_disagree,
            "max_abs": float(absd.max()) if absd.size else 0.0, "max_rel": float(rel.max()) if rel.size else 0.0,
            "max_ulps": int(np.abs(a[finite].view(np.int64) - b[finite].view(np.int64)).max()) if absd.size else 0}


# Quantiles: one sample (build.py summaries, scan.py widths and null maxima, scan/build nanmedians).
one_a, one_b = [], []
for n in (1, 2, 3, 5, 10, 50, 200, 1000, 5000):
    for _ in range(40):
        x = rng.gamma(2.0, 1.0, n) * 10.0 ** rng.integers(-2, 3)
        if rng.random() < 0.3:
            x = np.round(x, 1)
        for k in (0.05, 0.5, 0.95, 0.99):
            one_a.append(float(np.quantile(x, k)))
            one_b.append(float(percentile(x, k)))
        x[rng.random(n) < 0.2] = np.nan
        if np.isfinite(x).any():
            one_a.append(float(np.nanmedian(x)))
            one_b.append(float(percentile(x[np.isfinite(x)], 0.5)))
# Columns: crossing.py nanquantile(axis=0) and build.py quantile(axis=0).
col_a, col_b = [], []
for rows, cols in ((5, 3), (50, 20), (200, 40), (1000, 25)):
    for _ in range(10):
        x = rng.lognormal(0.0, 1.0, (rows, cols))
        x[rng.random(x.shape) < 0.1] = np.nan
        levels = [0.05, 0.5, 0.95]
        col_a.append(np.nanquantile(x, levels, axis=0))
        col_b.append(column_percentiles(x, levels)[0])
quantiles = {"one_sample": diff(one_a, one_b),
             "columns": diff(np.concatenate([a.ravel() for a in col_a]), np.concatenate([b.ravel() for b in col_b]))}
x2k = rng.gamma(2.0, 1.0, 2000)
grid = rng.lognormal(0.0, 1.0, (500, 40))
quantile_time = {"numpy_quantile95_2000": median_time(lambda: np.quantile(x2k, 0.95), 500),
                 "pynumerics_percentile95_2000": median_time(lambda: percentile(x2k, 0.95), 500),
                 "numpy_nanquantile_500x40": median_time(lambda: np.nanquantile(grid, [0.05, 0.5, 0.95], axis=0), 200),
                 "pynumerics_column_percentiles_500x40": median_time(
                     lambda: column_percentiles(grid, [0.05, 0.5, 0.95]), 200)}

# L-moments: rows of NaN-padded exceedances.
la, lb = [], []
small_counts = 0
for sites, length in ((10, 4), (30, 50), (100, 400), (200, 2000)):
    for _ in range(5):
        x = rng.gamma(0.8, 2.0, (sites, length))
        x[rng.random(x.shape) < 0.3] = np.nan
        x[0, 3:] = np.nan  # one site with three values
        l1, l2, l3 = lmoments_padded(x)
        moments, _ = column_linear_moments(x.T)
        la.append(np.stack([l1, l2, l3]))
        lb.append(np.stack([moments[0], moments[1], moments[2] * moments[1]]))
        small_counts += int(np.sum(np.isfinite(x).sum(1) < 4))
lmoments = {"l1": diff(np.concatenate([a[0] for a in la]), np.concatenate([b[0] for b in lb])),
            "l2": diff(np.concatenate([a[1] for a in la]), np.concatenate([b[1] for b in lb])),
            "l3": diff(np.concatenate([a[2] for a in la]), np.concatenate([b[2] for b in lb])),
            "rows_with_fewer_than_four_values": small_counts}
x_site = rng.gamma(0.8, 2.0, (200, 2000))
x_site[rng.random(x_site.shape) < 0.3] = np.nan
lmoment_time = {"lmoments_padded_200x2000": median_time(lambda: lmoments_padded(x_site), 50),
                "column_linear_moments_200x2000": median_time(lambda: column_linear_moments(x_site.T), 50)}
json.dump({"quantiles": quantiles, "quantile_time_s": quantile_time, "lmoments": lmoments,
           "lmoment_time_s": lmoment_time}, sys.stdout, indent=2)
