# Performance benchmarks

Two layers measure Stochastics' speed:

- **Micro-benchmarks** (`benchmarks/`, pytest-benchmark) time each hot kernel on a fixed
  synthetic world. CI runs them as an informational job (shared runners vary by
  more than the 10 % a regression gate would need) and keeps the JSON as an artifact.
- **The cross-tool suite** (`benchmarks/suite/`) runs matched tasks on the real Duwamish
  catalog (1,378 storms, 4,741,698 storm-placement pairs, 119 watershed cells, 3,441
  placements), with stormhub, RainyDay and SLAM on the same inputs where they do the same task, run
  deliberately on one workstation. Every number below
  is copied from a JSON receipt in `receipts/` (machine, CPU, interpreter, library versions, git
  revisions, input identities, and the machine load when the receipt was written);
  `receipts.md` tabulates all of them (`python benchmarks/suite/report.py`).

Machine: Intel Core Ultra 9 185H (22 logical CPUs), 64 GB, Windows 11; CPython 3.14.3,
NumPy 2.5.4, SciPy 1.18.1, numba 0.68.0. The "after" columns below were measured on a quiet machine
(receipts record 10-16 % load); the "before" column was measured earlier at 20-29 % load.

Receipts recorded before the package took its current name had their package and command names updated to the
current ones; their timings, inputs and digests are unchanged. Their `catalog_fingerprint` is the one the Duwamish
catalog had when they were recorded (`2cb5e34178cc...`); the same storms now have the fingerprint `b51fce263b8b...`.

Every optimized kernel reproduces its earlier results bit for bit. Each receipt carries SHA-256 digests of the
computed arrays, so a before and after pair shows the same results.

## T3: transposition preparation (Duwamish, 24-hour peak duration)

| Stage (s) | Before | After |
|---|---:|---:|
| rasterize watershed and domain | 0.126 | 0.006 |
| placements (restrict and valid set) | 0.002 | 0.004 |
| kernels (time collapse, placement sets) | 1.904 | 0.368 |
| enumerate all pairs (sorted per storm) | 13.695 | 0.171 |
| depth table, whole block | 24.329 | 1.595 |
| depth table, 24-hour peak | 328.610 | 4.862 |
| **total** | **368.667** | **7.059** |

Receipts: before `t3-stochastics-baseline-7ed3c09-20261017T162220Z.json` (the `7ed3c09`
source); after, the per-stage medians of `t3-stochastics-round2-20261017T222430Z.json`,
`...T222451Z.json` and `...T222511Z.json` (totals 7.059, 7.025, 7.157). Stochastics is 52 times
faster than before. Two changes removed the shared catalog work that dominated the whole-block table: a large
catalog now hashes its rainfall fingerprint concurrently with its content fingerprint while it is
built (the bytes of both digests are unchanged; the rainfall digest no longer costs a second
5.5 s pass), and the block validation is one compiled pass. Catalog loading (8.0-8.8 s) is not part
of the comparison.

The first process after an install or an upgrade compiles the kernels once (9.4 s, the `warmup`
stage of `t3-stochastics-final-20261017T183837Z.json`); later processes load them from numba's
on-disk cache in about 0.5 s (`warmup` in the after receipts).

## T4: depth-frequency analyzer and SST event sampling (Duwamish)

| Stage (s) | Before | After |
|---|---:|---:|
| analyzer, 2,000 events and years, cold | 33.792 | 2.456 |
| analyzer, same, warm (sweep cached) | 13.236 | 1.424 |
| analyzer, 100,000 events and years, warm | 49.956 | 2.593 |
| whole-block depth table | 21.099 | 1.626 |
| event sampler construction (4 bands) | 11.070 | 1.362 |
| 1,000,000 sampled events | 0.672 | 0.395 |

Receipts: before `t4-stochastics-baseline-7ed3c09-20261017T182247Z.json`; after, the per-stage medians of
three runs, `t4-stochastics-round3-20261017T234053Z.json`, `...T234118Z.json` and `...T234142Z.json`
(one-million-event runs 0.420, 0.389, 0.395 s); all three carry the same digests of the analyzer curves and of the
sampled rows. Event sampling draws and writes every row in one compiled pass.

## T1: daily storm search and ranking (Duwamish D72, 16,771 windows)

| Tool | Seconds (median of three) | Runs | Receipts |
|---|---:|---|---|
| stormhub `34aacea` (search including ranking) | 5,870.9 | earlier record | `t1-predecessor-stormhub-20261017T173755Z.json` |
| Stochastics statistics | 157.5 | 207.7, 157.5, 156.0 | `t1-stochastics-stats-r{1,2,3}-*.json` |

The statistics are the matched stage (the same arguments: 8 workers, the same cached AORC
objects); ranking takes about 2 s on either side (`t1-stochastics-rank-20261017T175935Z.json`).
Stochastics' statistics are 37 times faster than stormhub's search. The first Stochastics run includes the one-time compilation of the new archive kernels.
The stormhub median comes from the Duwamish storm-search benchmark record (three fresh-process
runs on this workstation), copied with the SHA-256 of its summary; Stochastics' ranking on the
published row order matches the published ranking exactly.

## T2: hourly 72-hour placement scan

| Run | Seconds | Receipts |
|---|---:|---|
| Stochastics, full record (402,504 windows, 20 year workers), median of 748.0, 793.1, 751.9 | 751.9 | `t2-stochastics-full-record-scan-r{1,2,3}-*.json` |
| Stochastics, one year (8,760 windows): read, accumulate, 3 placement sets, 2 kernels | 37.8 | `t2-stochastics-vs-rainyday-20261017T223006Z.json` |
| RainyDay `catalogFFT_irregular`, same fields, binary kernel only (scoring only) | 148.2 | same |
| Building the window fields for the RainyDay rows | 12.8 | same |
| RainyDay `catalogNumba_irregular`, every window of the year (scoring only) | 531.3 | `t2-stochastics-vs-rainyday-20261017T175234Z.json` |

On one year Stochastics does more work
(I/O, two kernels, restricted placement sets) 3.9 times faster than RainyDay's FFT scorer alone
and 14 times faster than its Numba scorer. The scan's FFT bits are unchanged: each correlation
batch is split into contiguous spans of fields on a process-wide thread pool sized to the cores
the running year scans leave free, and each field's transforms are independent of the others.
RainyDay's two scorers were compiled verbatim from `Source/RainyDay_utilities_Py3/
RainyDay_functions.py` at `90d88d0`; its module imports GDAL, netCDF and geopandas stacks the
scorers do not use.

## T5: placement sampling (100,000 draws over the 3,441 valid placements)

| Tool | Seconds | Receipt |
|---|---:|---|
| RainyDay `numbakernel_fast`/`kernelloop` (`90d88d0`) | 2.640 | `t5-stochastics-vs-rainyday-20261017T172415Z.json` |
| Stochastics (`sample_placement` rule, vectorized) | 0.00062 | same |

Stochastics draws about 4,200 times faster. RainyDay's cumulative-kernel search routine returns,
for a uniform falling in a run of zero-weight cells, the run's first cell, which is outside the
valid set: 4,330 of the 100,000 draws of the routine land on such cells; the other 95,670 agree
exactly. The comparison
measures that search routine. At `90d88d0` RainyDay's driver no longer reaches it for uniform
transposition: since its storm-placement fix it draws uniformly among the positions where the
domain covers the watershed footprint (`Source/RainyDay_Py3.py` lines 2022-2027 and 2258-2264), and
its kernel-based scheme, the remaining caller of the search, exits at line 2251. The full mapping
of RainyDay's options is in `docs/reference/rainyday-differences.md`.

## T6: stormhub 6819c65's storm search on a local store

T1's stormhub column is an earlier record (stormhub `34aacea`), because stormhub reads the AORC
bucket over the network. T6 runs stormhub `6819c65` (storm-cloud-plugin `d754419`'s pin) on this
machine from a local store, beside Stochastics on the same counts:
`benchmarks/suite/t6_stormhub_search.py make` writes two years of hourly AORC-encoded counts on a
128 by 192 cell window (90 moving storms, background noise, a corner never observed) and a
watershed of 1,176 kernel cells; both sides search daily 72-hour windows from 2015-01-01T00 to
2016-12-29T00 (729 windows). stormhub runs in its reference image (Linux container, CPython 3.12)
from a Zarr store chunked (144, 128, 256) and compressed with zstd like the bucket, with the two
bucket-reading functions replaced as in the STAC reference; Stochastics reads a chunk cache of the
same counts.

| Stage (s) | stormhub, 1 worker | stormhub, 8 threads | Stochastics, 1 worker | Stochastics, 8 workers | Stochastics, 1 worker, Linux |
|---|---:|---:|---:|---:|---:|
| storm statistics (search) | 282.616 | 331.511 | 3.176 | 2.246 | 1.625 |
| ranking | 0.093 | 0.079 | 0.018 | 0.018 | 0.017 |
| setup outside the comparison (store or cache write) | 37.6 | 23.5 | 12.5 | 8.6 | 5.1 |

Receipts: `t6-stormhub-w1-20261024T183706Z.json`, `t6-stormhub-w8-20261024T184309Z.json`,
`t6-stochastics-w1-20261024T184340Z.json`, `t6-stochastics-w8-20261024T184404Z.json` and
`t6-stochastics-w1-linux-20261024T184915Z.json` (Stochastics medians of three). The search is 89
times faster on one worker (174 times in the Linux container, the platform stormhub ran on).
stormhub's worker threads did not help (its search holds the interpreter lock through dask and
xarray); Stochastics parallelizes by calendar year, so two years give at most two busy workers.
Other work on the machine left 25-44 % load when the receipts were written; the ratios are large
enough that this does not change them. The Linux receipt carries no git revision (the image has no
git); it ran the worktree at `f1cc314`.

Results: 728 of the 729 statistics lines are identical. The other line (2015-10-09T00) has two
placements with equal kernel sums (15,279 counts): stormhub `6819c65` scores placements with
`scipy.signal.fftconvolve`, whose rounding picks one of them, while Stochastics sums exactly and
keeps the first in stormhub's earlier loop order. The rankings differ at rank 59, a tie of the
rounded mean (5.49 in on 2015-04-13 and 2015-04-14, overlapping windows): the `strict` profile
takes the earlier date, stormhub its pandas sort order. stormhub's own ranking also depends on its
worker count: with eight threads its statistics rows come out of date order and its rank 58 changes
from 2015-11-04 to 2015-11-05 (another tie). The receipts' Stochastics rankings use the `strict`
profile; the default `stormhub-6819c65` profile, added since, reproduces both of stormhub's rankings
byte for byte from its two statistics tables, which are committed with the small comparison of the
same programs in `tests/gridded/fixtures/stormhub_search/` (`tests/gridded/test_stormhub_search_parity.py`).

## T7: SLAM transposition domains

`benchmarks/suite/t7_slam_domain.py` runs the domain fixture of `tests/domain/` (24 by 28 cells,
six years of twelve hourly days) for the reference's three CLMPV runs (mean SIM 2 and 4, mean SIG
0.05 and 0.25, median SIM 3; 10,000 bootstrap trials). SLAM-SIGSIM `1a55b2a` runs as slam-plugin
`acb2edd` runs it, one interpreter per stage script, in the SLAM reference image.

| Stage (s) | SLAM-SIGSIM | Stochastics, Windows | Stochastics, Linux |
|---|---:|---:|---:|
| PP2WAP (6 calls) | 21.319 | | |
| AMC (6 calls) | 7.834 | | |
| LMC (2 calls) | 49.725 | | |
| CLMPV (3 calls) | 9.664 | | |
| driver total, with staging | 93.207 | | |
| three domain runs, `slam-compatible` | | 2.683 | 2.148 |
| three domain runs, `corrected` | | 2.802 | 2.075 |

Receipts: `t7-slam-20261024T184544Z.json` and `t7-stochastics-20261024T184607Z.json` (Windows),
`t7-stochastics-20261024T184643Z.json` (the Linux image); Stochastics medians of three. Each
Stochastics call runs all four stages, so its total repeats PP2WAP, AMC and LMC three times where
SLAM runs them once; it is still 35 times faster. Most of SLAM's time is per-process start and numba
compilation of its stage scripts, as the plugin runs them; on a fixture this small that dominates,
so the ratio says little about a full-size AORC domain, which has not been timed. The machine
carried 77 % load while the SLAM receipt was written.

## T8: event-recipe throughput

`benchmarks/suite/t8_recipe_throughput.py`; warm medians of the last three of four repeats in one
process, events per second in parentheses.

Mode 1 volume frequency (`generate_volume_frequency`, 20 Gumbel bins, two hydrographs, 72 steps):
20,000 events in 0.032 s (633,388/s), 200,000 in 0.295 s (678,824/s), 2,000,000 in 3.443 s
(580,922/s); receipt `t8-mode1-20261024T184711Z.json`.

SST on the micro-benchmark world: `generate_sst_fixed_quota` (uniform design, four strata),
100,000 events in 1.524 s (65,604/s), and `generate_sst_iid`, 100,000 events in 0.296 s
(337,789/s); receipt `t8-sst-20261024T184727Z.json`.
The T8 receipts are Windows, at 25-29 % machine load.

## T9: storm-cloud-plugin end to end

`benchmarks/suite/t9_storm_cloud.py` runs storm-cloud-plugin `d754419` unchanged, all five actions
(download-inputs, process-storms with its rolling scan, convert-to-dss, create-grid-file,
upload-outputs) with one worker, against a local `motoserver/moto` 5.0.28 object store that holds the
payload, the polygons and an AORC mirror (yearly Zarr stores chunked and compressed like the bucket,
with a deterministic 2-m temperature field). The image (`benchmarks/suite/storm_cloud/Dockerfile`)
derives from the local stormhub reference image and adds only the cloud-compute SDK wheel storm-cloud
pins (1.1.0, hash checked, without its `tiledb` dependency, which the plugin's code never imports),
boto3 1.41.5 (matching the image's botocore; storm-cloud pins 1.35.86) and dataclasses-json 0.5.14,
about 330 kB in all. storm-cloud-plugin's checkout has no LICENSE file, so its code runs from a
read-only mount and none of it is copied here; the receipts record this. Stochastics then computes
the same statistics, ranking (default profile) and storm-cloud-layout DSS files from a chunk cache of
the same counts and compares them with what storm-cloud uploaded.

| Case | storm-cloud process-storms (s) | storm-cloud convert-to-dss (s) | storm-cloud run (s) | Stochastics statistics (s) | Stochastics extraction and DSS (s) |
|---|---:|---:|---:|---:|---:|
| `stac`: committed STAC parity inputs, 11 windows, top 3 | 7.2 | 3.8 | 14.2 | 0.076 | 0.230 |
| `t6`: the T6 store, 729 windows, top 10 | 31.2 | 9.2 | 44.6 | 3.283 | 1.110 |

Receipts: `t9-storm-cloud-stac-20261024T193838Z.json`, `t9-stochastics-stac-20261024T193846Z.json`,
`t9-storm-cloud-t6-20261024T194024Z.json`, `t9-stochastics-t6-20261024T194109Z.json` (Stochastics on
Windows, medians of three; storm-cloud in its Linux container, one run, action times as the plugin
logs them to 0.1 s). Seeding the mirror (2.8 s and 40.0 s) is outside the comparison. storm-cloud's
rolling scan searches the T6 store 9 times faster than stormhub's own search (T6: 282.6 s), and
Stochastics' statistics are another 9.5 times faster. The machine carried 26-58 % load.

Results:

- `stac`: storm-stats.csv and ranked-storms.csv are byte-identical, and so are the three DSS file
  names and all 432 records (pathnames, every header field, every cell bit).
- `t6`: ranked-storms.csv and the ten DSS files (1,440 records) are byte-identical. storm-stats.csv
  differs in one of 729 lines, the window 2015-10-09T00 with two equally deep placements that T6
  documents; storm-cloud's rolling scan writes exactly stormhub's own table there, tie included.
- storm-cloud's `catalog.grid` and STAC tree are uploaded and digested in the receipts but not
  compared here; the `.grid` and STAC writers have their own parity records.

## T10: temperature co-transposition and initial-condition resampling

`benchmarks/suite/t10_temperature_ic.py --events 20000 --storms 20` on a synthetic Trinity-scale world (275 by 439
cells, 43 sub-basins, a 45-year daily state record of 91 columns), Windows, one thread, 2026-10-26:

| Stage | Items | Wall (s) |
|---|---:|---:|
| `recipe-generate` (uniform design, temperature declared) | 20,000 events | 0.947 |
| `temperature-materialize` (21 days, daily means and Hamon PET; 139 us/event) | 20,000 events | 2.783 |
| `ic-window` (`derive_seasonal_kernel_window`, once per study) | 91 columns | 0.471 |
| `ic-sample-seasonal-kernel` (window supplied) | 20,000 events | 0.197 |
| `ic-sample-date` | 20,000 events | 0.196 |
| `ic-sample-season` | 20,000 events | 0.182 |

The seasonal-kernel sampler costs what the fixed-window arms cost; the window's derivation (the curvature term
included) is a one-off half second.

## storm-cloud-plugin

Cloned read-only at `d754419` (`USACE-Cloud-Compute/storm-cloud-plugin`). Its compute is
stormhub's storm search through a fork pinned as a git submodule (`lib/stormhub`), with
`src/actions/rolling_scan.py` replacing stormhub's per-date `collect_event_stats` by one running
cumulative sum per year: the T1 task. It is not a T1 row: it reads AORC through `s3fs` from the
NOAA bucket or an AORC mirror, never from the chunk cache the T1 rows read, so on the Duwamish record
it would time the network. T6 times the same stormhub code from a local store, and T9 runs
storm-cloud itself against a local object store holding an AORC mirror.

## Micro-benchmarks (synthetic world, median milliseconds)

| Kernel | Before (`7ed3c09`) | After | Speed-up |
|---|---:|---:|---:|
| rasterize, 256-vertex watershed | 7.082 | 0.326 | 21.7 |
| rasterize, 2,000-vertex domain | 567.108 | 2.310 | 245.5 |
| valid placements | 2.288 | 2.453 | 0.9 |
| kernel preparation | 4.198 | 1.609 | 2.6 |
| basin-average depths, every placement | 15.412 | 1.110 | 13.9 |
| enumeration sweep | 16.333 | 0.480 | 34.0 |
| depth table, whole block | 19.148 | 8.540 | 2.2 |
| depth table, 24-hour peak | 557.041 | 13.989 | 39.8 |
| depth table, 23.5-hour peak | 546.618 | 12.612 | 43.3 |
| 50 survivals | 18.673 | 0.569 | 32.8 |
| find_peak, 720 steps | 0.144 | 0.011 | 13.1 |
| sort_pairs with ties, 20,000 pairs | 36.453 | 1.393 | 26.2 |
| assembler, 20,000 events and levels | 190.578 | 91.590 | 2.1 |
| analyzer run, 2,000 | 188.360 | 121.133 | 1.6 |
| analyzer run, 20,000 | 425.910 | 132.273 | 3.2 |
| event sampler construction | 5.279 | 1.030 | 5.1 |
| 20,000 sampled events | 6.558 | 2.354 | 2.8 |

From `micro/baseline-7ed3c09.json` (the `7ed3c09` source on the same interpreter) and
`micro/final.json`. The valid-placement code is unchanged NumPy; its row read 1.365, 1.471 and 2.453 ms in the last three recorded runs, the spread of a millisecond-scale benchmark. The whole-block table on the small world is dominated by its two context
fingerprints; the assembler row by its 20,000 per-event `add` calls (the analyzer adds each
stratum's events in bulk).

## N3: the Numerics swap (Python reproductions to RMC.Numerics)

The package replaced its Python reproductions of RMC.Numerics with calls into `Numerics.dll` through
`pynumerics` (published as `rmc-numerics` when these receipts were recorded; their `environment` key reads
`pynumerics`). `benchmarks/suite/n3_numerics.py` times the workloads those reproductions set, through
public entry points that exist on both sides, in one warm process (median of three); the receipts carry
SHA-256 digests of every output, and the two receipts' digests are identical, so the swap changed no
value. Before: `n3-numerics-before-twins-*.json` (the `6739b18` source); after: `n3-numerics-after-*.json`.

| Stage (s) | Python reproductions | RMC.Numerics | After / before |
|---|---:|---:|---:|
| GEV curve estimate, 10,000 sets (linked, Latin hypercube) | 1.598 | 0.245 | 0.15 |
| GEV curve estimate, 10,000 sets (plain, simple random) | 1.639 | 0.226 | 0.14 |
| parameter sampler, 10,000 sets at 20 record lengths | 0.009 | 0.082 | 9.14 |
| Atlas 14 width-matching solve, 10,000 sets | 0.365 | 1.079 | 2.96 |
| expected curve, 10,000 sets | 1.653 | 0.159 | 0.10 |
| GEV quantile fit, 50 repeats | 0.131 | 0.138 | 1.05 |
| magnitude stratification, 100 x (20 bins x 50 draws) | 0.305 | 0.133 | 0.43 |

The ensemble summaries moved into Numerics' own `UncertaintyAnalysisResults` (one call over a .NET
member array) and run seven to nine times faster. Two paths stay slower than the reproductions they
replaced, both because Numerics has no member that takes a parameter matrix, so a parameter row crosses
the runtime boundary on its own: the width-matching solve evaluates one GEV quantile per row through a
reused probe (`SetParameters` then `InverseCDF`, about 4 microseconds a row against 1.2 for the
reproduction), and the plain sampler redrew its seeded multivariate normal at each record length in
.NET (2.6 ms a call, once per solver step; it draws its unit sample once in the current source, below).
Both are far from the hot loops of a run (a solve takes
about a second), and the fix is an upstream Numerics member (a quantile over parameter sets, or a
summary built from parameter rows).

Two binding fixes in `pynumerics` made the per-call cost small: scalar members bind their `double`
overload once per object (pythonnet otherwise resolves the overload group on every call, about six
times the call itself), and `Marshal.Copy` binds its exact overloads once per process (resolving its
dozen overloads cost about 170 microseconds per transfer).

Micro-benchmarks (median ms, `micro/numerics-swap-before.json` and `micro/numerics-swap-after.json`,
same machine, consecutive runs; the kernels that do not call Numerics are unchanged within noise):

| Benchmark | Before | After | After / before |
|---|---:|---:|---:|
| `test_assembler_levels` | 95.899 | 17.099 | 0.18 |
| `test_analyzer_run_2000` | 135.054 | 43.705 | 0.32 |
| `test_analyzer_run_20000` | 156.686 | 51.644 | 0.33 |
| `test_event_sampler_construct` | 1.045 | 1.043 | 1.00 |
| `test_sample_events` | 2.245 | 2.509 | 1.12 |

### The plain sampler's unit draw

The plain simple-random cell draws its unit sample once per `ParameterSampler`, like the other
cells, instead of building a seeded multivariate normal at `Sigma(1) / n` for every record length.
Medians of five runs, `--skip-tests`, same machine, consecutive runs
(`n3-numerics-plain-unit-draw-before-20261018T130210Z.json`, `...-after-20261018T141819Z.json`):

| Stage (s) | Before | After | After / before |
|---|---:|---:|---:|
| `sampler_sets` (10,000 sets at 20 record lengths) | 0.093 | 0.013 | 0.14 |
| `frequency_curve_plain` | 0.187 | 0.169 | 0.90 |
| `record_length_solve` | 0.853 | 0.882 | 1.03 |
| `expected_curve` | 0.184 | 0.200 | 1.09 |

The sampler maps 20 record lengths seven times faster. The width-matching solve does not speed up
measurably: its cost is the per-row quantile through the reused probe described above, and the
redraws it no longer makes (about 2.6 ms a step) sit inside the run-to-run noise of a 0.85 s solve;
the curve estimate and the expected curve draw at one record length and are unchanged within noise.
The digests of `frequency_curve_plain`, `sampler_sets` and `record_length_solve` move (the draws'
last bits), the others are identical.

### The width-matching solve on ParameterSetQuantiles

`parameter_quantiles` passes the whole parameter matrix to RMC.Numerics'
`UnivariateDistributionBase.ParameterSetQuantiles` in one call (through `pynumerics`'
`parameter_set_quantile_table`) instead of one row at a time; a matrix holding an invalid row falls back
to the per-row probe, so the error is unchanged. Receipts `n3-numerics-parameter-quantiles-before-*.json` and
`n3-numerics-parameter-quantiles-after-*.json` (consecutive runs, the interim locally built `Numerics.dll` recorded in
each receipt's `environment.numerics`): the Atlas 14 width-matching solve takes 1.555 s before and
0.351 s after, against 0.365 s for the retired Python reproduction. All seven digests are identical
before and after and equal those of `n3-numerics-plain-unit-draw-after-*.json` (RMC.Numerics 2.2.0), so
neither the local assembly nor the batched call moves a value. The machine carried other work while
these two receipts were recorded, so the other stages are not comparable with the
earlier receipts.

## Reproducing

```
pip install -e ".[gridded,catalogs,frequency,geo,bench]"
pytest benchmarks --benchmark-only
python benchmarks/suite/t3_preparation.py --side stochastics --catalog CAT --watershed W.gpkg --domain D.gpkg
python benchmarks/suite/t4_sampling.py --side stochastics --catalog CAT --watershed W.gpkg --domain D.gpkg
python benchmarks/suite/t5_placement_sampling.py --catalog CAT --watershed W.gpkg --domain D.gpkg --rainyday RainyDay_functions.py
python benchmarks/suite/t2_hourly_scan.py --geometry G --cache-dir C --year 2019 --rainyday RainyDay_functions.py
python benchmarks/suite/time_command.py --task t1 --side stochastics-stats -- python -m stochastics.gridded stats ...
python benchmarks/suite/n3_numerics.py --label after
python benchmarks/suite/t6_stormhub_search.py make --out DIR
python benchmarks/suite/t6_stormhub_search.py stormhub --inputs DIR --workers 1
python benchmarks/suite/t6_stormhub_search.py stochastics --inputs DIR --workers 1
python benchmarks/suite/t7_slam_domain.py slam --slam SLAM-SIGSIM --plugin SLAM-PLUGIN
python benchmarks/suite/t7_slam_domain.py stochastics
python benchmarks/suite/t8_recipe_throughput.py mode1
python benchmarks/suite/t8_recipe_throughput.py sst
python benchmarks/suite/t9_storm_cloud.py prepare --out DIR
python benchmarks/suite/t9_storm_cloud.py storm-cloud --inputs DIR --plugin STORM-CLOUD-PLUGIN
python benchmarks/suite/t9_storm_cloud.py stochastics --inputs DIR
python benchmarks/suite/report.py
```
