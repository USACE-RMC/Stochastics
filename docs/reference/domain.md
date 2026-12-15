# SLAM transposition domains

`stochastics.domain` draws the transposition domain of a watershed for stochastic storm transposition:
the region around the watershed whose storms can be moved onto it. It is a port of **SLAM** (Spatial
L-moments of Annual Maxima) as published in SLAM-SIGSIM by Benjamin FitzGerald, and of the
**slam-plugin** cloud-compute wrapper by USACE Cloud Compute. Both are under the MIT licence; their licence
texts ship with the package in `stochastics/domain/LICENSES/` (`SLAM-SIGSIM.txt`, `slam-plugin.txt`) and
must accompany any copy of these modules.

The watershed comes in as GeoJSON and the domains go out as GeoJSON; no shapefile is read or written
between stages, and nothing is written to disk unless `write_domain_geojson` is called. The stages need
the `domain` extra (`rasterio`, `shapely`, `pyproj`: GDAL to burn and vectorize cells, GEOS to smooth
outlines, PROJ for EPSG:6933 areas); importing the package needs none of it.

```
pip install "hydrostochastics[domain]"
```

## The stages

An *anchor* is the north-west corner cell of one placement of the watershed mask; latitude ascends with
the row index, as AORC stores it, so the footprint of anchor `(r, c)` covers rows `r - h + 1` through `r`
and columns `c` through `c + w - 1`. Every stage refuses a grid whose latitude or longitude does not strictly
ascend: on a north-up grid the footprints would fall on the mirrored rows without any other sign.

| SLAM stage | slam-plugin action | Here | What it computes |
|---|---|---|---|
| (input) | `geojson_to_shp` | `read_watershed`, `watershed_mask` | the watershed polygons, burned with GDAL's `all_touched` rule and cropped to the cells whose centres lie in the watershed's bounding box; cells missing or negative at any stamp of the reference record are dropped |
| (input) | `aorc_to_daily_nc` | `search_window`, `coarsening_factor`, `coarsen` | the clip to the watershed's bounding box plus a buffer, and the optional integer-factor resample (NaN-skipping mean, sum or maximum over each block, trailing rows and columns trimmed); reading AORC and writing the daily files is `stochastics.exports.rainyday.export_rainyday_archive` |
| PP2WAP (`1.PP2WAP.py`) | `pp2wap` | `fill_in_domain_gaps`, `watershed_average_precipitation` | per year: missing in-domain cells set to 0, then the mean precipitation under every placement at every stamp, rounded to 0.1 mm |
| AMC (`2.AMC.py`) | `amc` | `annual_maxima` | per year: the largest D-hour total at every anchor, its window and SLAM's `file_days` |
| LMC (`3.LMC.py`) | `lmc` | `spatial_l_moments`, `watershed_annual_maxima` | the spatial L-moments (`l1`, L-CV, `t3`, `t4`, from RMC.Numerics) of the mean and the median composite annual-maximum field at every anchor positive in every year, and the watershed's own annual-maximum storms at the home placement |
| CLMPV (`4.CLMPV.py`) | `clmpv` | `bootstrap_l_moments`, `similarity_p_values`, `similarity_domains`, `significance_domains` | a 10,000-trial bootstrap of the watershed's composite L-moments (years drawn from the caller's seed), two-sided p-values per anchor, and the SIM domain (grown on the p-value sum to a multiple of the watershed's area) or the SIG domain (anchors passing all four Benjamini-Hochberg tests at a level, connected to the home anchor) |

`build_transposition_domains` chains the stages as the plugin's actions chain SLAM's scripts: one PP2WAP
and one AMC per calendar year, the gap fill before PP2WAP and before LMC, years whose maxima are all
missing dropped before LMC, LMC reading only the days the windows span (the first of them is the grid
reference of LMC's mask), and CLMPV's mask built from the first day of the record after missing values
inside the watershed are set to 0.

<!-- snippet: skip needs a RainyDay-format precipitation archive and a study watershed -->
```python
from pathlib import Path

from stochastics.domain import build_transposition_domains, read_watershed, write_domain_geojson
from stochastics.exports.rainyday import day_file_name, read_rainyday_day

archive = Path("rainyday-archive")
days = [...]  # the calendar days of the archive
seeds = {...}  # the plugin's seeds.json entry for this job

run = build_transposition_domains(
    days,
    lambda day: read_rainyday_day(archive / day_file_name("AORC", day)),
    read_watershed("watershed.geojson"),
    duration_hours=24,
    mode="SIM",
    values=[10, 20],
    seed=seeds["realization_seed"],
)
write_domain_geojson("transposition-domain.geojson", run.similarity, metadata=run.metadata)
```

One year of the record is held in memory at a time. Missing values are NaN to every stage; the RainyDay
archive's fill value -9999.0 is read as missing, as the plugin's xarray reads a file with that
`_FillValue`.

## Output

`write_domain_geojson` writes an RFC 7946 FeatureCollection, one feature per drawn domain, in longitude
and latitude: the transposition-domain file, format identifier `stochastics.domain.transposition-domain`
version `1.0`. The collection's foreign members are `format`, `format_version` and, when given, `metadata`
(`TranspositionDomainRun.metadata`: `compatibility`, `mode`, `composite`, `duration_hours`, `bootstrap` (the
random stream `{"generator", "master_seed", "stream", "seed"}`), `bootstrap_trials`,
`excluded_bootstrap_trials` and `dropped_years`). The feature properties keep SLAM's attribute names: `area_mult`, `area_km2`, `area_ratio`
and `mode` for SIM; `GSL`, `area` (square degrees), `original_polygons` and `mode` for SIG. A SIM size
whose outline is empty, or a SIG level no anchor passed, gets no feature, as SLAM writes no file for it.
`TranspositionDomainRun` holds every intermediate product (the masks, the annual maxima, the L-moment
fields, the home storms, the bootstrap, the p-values, the SIG test arrays) in memory.

## Corrected and SLAM-compatible behaviour

Every stage takes `compatibility`: `"corrected"` (the default) or `"slam-compatible"`. The sample L-moments
are RMC.Numerics' (`Statistics.LinearMoments` through `pynumerics.statistics.linear_moments`) in both; the
L-CV is `l2 / l1`, the one ratio Numerics does not return.

| Where | Corrected (default) | SLAM-compatible (as SLAM-SIGSIM computes it) |
|---|---|---|
| AMC, first window | every window of D consecutive season stamps is formed, including the one starting at the first stamp | the window of stamps 0 through D - 1 is never formed |
| AMC, missing stamp | a missing stamp counts 0 in the running sum and voids only the windows that contain it; `depth` and the window name the same complete window | the missing stamp propagates through the running sum and voids every later window; `depth` is the largest earlier total, but `numpy.argmax` takes the first voided total, so the window start and end name the window right after the gap |
| AMC, a season of exactly D stamps | one window | refused (D + 1 stamps needed) |
| AMC, missing hours (a missing day in the record) | a window whose first and last stamps are not D - 1 hours apart is void, as a window holding a missing value is | SLAM forms windows over stamp positions and would join hours a day apart; `build_transposition_domains` refuses a year whose days inside the season are not consecutive |
| Bootstrap draws | `stochastics.random.generator` on the stream `TranspositionDomain:Bootstrap` of the caller's `seed` (a seeds.json seed; a seed past 31 bits is folded as `stochastics.random.cc_stream_name` folds it, `TranspositionDomain:Bootstrap#<high bits>`): `integers(0, years, size=(trials, years))`, row `t` the years of trial `t`; recorded as `{"generator": "PCG64", "master_seed", "stream", "seed"}` | `numpy.random.RandomState(42).randint(0, years, size=[years, trials])`, column `t`; no seed may be passed; recorded as `{"generator": "RandomState", "master_seed": 42, "stream": null, "seed": 42}` |
| Undefined bootstrap trials (a composite with fewer than four non-zero cells, or `l2` zero) | set aside before ranking; the count is `excluded_trials` and `excluded_bootstrap_trials` | kept, so every p-value of that statistic is NaN (SciPy's `nan_policy="propagate"`); SLAM itself stops with an error when a trial has fewer than four cells |
| SIG levels | each level is tested on every tested anchor; the results keep the order given | each level is tested on the anchors the previous level kept, in the order given |
| SIG domain cells | a cell is in the domain when any passing placement covers it | the per-cell placement counts are cast to `uint8` before the test, so a cell covered a multiple of 256 times drops out |

Zero-precipitation cells enter the L-moments by SLAM's rule in both modes: an anchor's statistics use every
watershed cell of its composite, zeros included, while each bootstrap trial drops its zero (and missing) cells.
The comparison therefore sets a dry-cell sample against a wet-cell one. `zero_cells` (on
`build_transposition_domains`, `spatial_l_moments` and `bootstrap_l_moments`; values in `ZERO_CELL_RULES`)
chooses a consistent rule instead:

| `zero_cells` | Anchor statistics | Bootstrap trials |
|---|---|---|
| `"kept-at-anchors"` (default) | every watershed cell, zeros included | zero and missing cells dropped |
| `"kept"` | every watershed cell, zeros included | missing cells dropped, zeros kept |
| `"dropped"` | zero and missing cells dropped | zero and missing cells dropped |

A run with a rule other than the default records it as `zero_cells` in `TranspositionDomainRun.metadata`, and
so in the GeoJSON `metadata` member; a default run's record has no such member and is unchanged.

The `file_days` of an annual maximum keep SLAM's convention in both modes: the days run from the file of
the stamp before the window to the file of its last stamp, a file covering 01:00 through 00:00 of the next
day (for a window that starts at the first stamp, the stamp before is taken one hour earlier).

On the fixture of `tests/domain`, the corrected mode moves 23 of the 1,806 anchor maxima (the first
window now counts), and with a different random stream (seed 20261022) the p-values and the larger SIM domains change: the
mean SIM domain at 4 times the watershed's area and the median one at 3 times differ from SLAM's by 1.3 and
15 percent of their area (symmetric difference); the SIM domain at 2 times and both SIG domains are
unchanged.

## Reproducing SLAM

In the SLAM-compatible mode the arithmetic is SLAM's operation for operation apart from the L-moments: the
same numba primitives on the same dtypes in the PP2WAP and LMC kernels, the same NumPy reductions in the
same array layouts, SLAM's bootstrap draws, SciPy's rank percentile, and the Benjamini-Hochberg comparison
of `statsmodels.stats.multitest.fdrcorrection`. `tests/domain/test_slam_parity.py` checks every stage
against outputs written by SLAM-SIGSIM's own scripts, driven by slam-plugin's action logic in a container
(`tests/domain/reference/README.md`), on Windows and on Linux. Everything is equal bit for bit, NaN for
NaN, except:

| Quantity | Tolerance (tightest that holds on the fixture) | Why |
|---|---|---|
| LMC `l1` | exact | `sum / n` in both, both sums sequential |
| bootstrap `l1` | 1 ulp | SLAM's sum there is NumPy's pairwise sum, Numerics' is sequential |
| bootstrap `l2` | 20 ulps | a weighted sum whose weights change sign, in two different forms (Numerics' probability-weighted moments, SLAM's direct estimator): about one digit lost to cancellation over the 31 basin cells |
| L-CV (LMC and bootstrap) | 40 ulps | `l2 / l1`, inheriting the `l2` difference |
| `t3` (LMC and bootstrap) | absolute 1.2e-14 | Numerics forms `t3 = 2 (3 b2 - b0) / (2 b1 - b0) - 3`: the error is a few ulps of 3 (an ulp of 4 is 8.9e-16) times the cancellation in `2 b1 - b0` (about 1 / L-CV, here 10), whatever the size of `t3` (down to 9e-5 here, where a relative bound means nothing) |
| `t4` (LMC and bootstrap) | absolute 4.8e-14 | the same, for `t4 = 5 (2 (2 b3 - 3 b2) + b0) / (2 b1 - b0) + 6` |
| EPSG:6933 areas (`area_km2`, `area_ratio`, the SIM stopping tests) | relative 1e-12 (observed 3.5e-16) | PROJ, through the platform's `sin` and `log`: the projected vertices differ by a few units in the last place between Linux and Windows |
| SIG `area` | relative 1e-14 | the reference reads it from a shapefile field of 15 significant digits |

Every p-value, pass flag, anchor pick and domain outline downstream of the L-moments stays bit for bit:
on the fixture no bootstrap value lies between SLAM's and Numerics' value of an anchor's statistic, so no
rank changes, and no domain outline changes. A rank could change on other data when a bootstrap value lies
within these tolerances of an anchor's statistic.

Other dependencies:

| Quantity | Depends on | Status |
|---|---|---|
| Domain outlines | GDAL's vectorizing and GEOS's buffer, union and simplify | bit for bit between GDAL 3.10.3 / GEOS 3.11.4 (the reference) and GDAL 3.12.2 / GEOS 3.14.1 on the fixture; an untested library pair may move a vertex |
| AMC maxima | the time chunks of the WAP files SLAM reads | SLAM's running sum is accumulated chunk by chunk (dask); `annual_maxima` accumulates one day per block, SLAM's layout when each daily file is one chunk, which is what the netCDF library of the reference image gives a WAP file (checked up to 24 by 300 by 500 cells); pass `block_lengths` to reproduce another layout |

An anchor selection is integer logic on the p-values and is exact. A SIM stopping test compares an area
ratio with the target, so an area within the band of a target could, in principle, take one more or one
fewer anchor on another platform.

Two places where this implementation does not follow SLAM's code literally in either mode, neither of which changes
a result SLAM produces:

- SLAM's LMC runs the anchors in blocks of 15 longitude columns and reads a precipitation slice as wide
  as the block's column count plus the mask width; when the columns of valid anchors are not contiguous,
  that slice is too narrow and its compiled kernel reads outside the array. This implementation computes every
  anchor on the whole grid, which is the same result whenever SLAM's slice is wide enough.
- SLAM's SIG pass count adds each domain placement with a slice that fails at the grid's southern or
  eastern edge; valid anchors never reach it. This implementation clips the placement at the edge instead of failing.

## Not reproduced

The HTCondor and DAGMan driver (`dagman/setupDAG.py`, the submit files, the pre and post scripts) and the
intermediate NetCDF files SLAM passes between stages (the WAP, annual-maximum, `LMCol`, `LMs`, `WSAM`,
`CLMPVResult`, `TestResult` and `AnchorPoints` files) are replaced by the in-memory results above. Reading
AORC Zarr stores directly (the plugin's `zarr_to_daily_netcdf`) is the package's archive reader and
RainyDay writer.

## Reference

::: stochastics.domain.watershed

::: stochastics.domain.grid

::: stochastics.domain.stages

::: stochastics.domain.similarity

::: stochastics.domain.domains

::: stochastics.domain.pipeline
