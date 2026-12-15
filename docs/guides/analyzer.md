# Depth-frequency analysis

`stochastics.transposition.analyzer` runs the storm transposition analyzer in pure Python. The
analyzer resamples catalog storms and their valid placements to estimate the annual exceedance
probability (AEP) of basin-average precipitation depth, and it reports diagnostics of how far into
rare AEPs the catalog and geometry can credibly support an estimate. `stochastics.transposition.rate`
calibrates the storm arrival rate to observed basin-depth quantiles. Both are deterministic bit for bit (see the [reference page](../reference/analyzer.md) for the
conventions).

| Object | Purpose |
|---|---|
| `StormTranspositionAnalyzer` | Configure, bind a catalog and geometry, validate, run, compute the diagnostics |
| `StormTranspositionAnalyzerResult`, `CredibleRangeDiagnostics` | The run result and the diagnostics table (`to_dict` for the dictionary forms) |
| `ArrivalRateCalibrator`, `ArrivalRateCalibration` | Calibrate the arrival rate and apply the frozen record |
| `create_analyzer`, `run_analyzer`, `compute_diagnostics`, `calibrate_arrival_rate` | The keyword surface returning dictionaries |

The examples continue from a catalog read by [`read_stormhub_catalog`](stormhub-catalogs.md), with
`watershed` and `domain` the masks of `stochastics.geometry.rasterize` on the catalog grid and
`region` the valid placements of `stochastics.geometry.valid_placements` (on the domain restricted by the
catalog's data validity).

## Create an analyzer

<!-- snippet: skip needs a study's storm catalog -->
```python
from stochastics.transposition.analyzer import StormTranspositionAnalyzer

analyzer = StormTranspositionAnalyzer(max_annual_aep=0.1, prng_seed=2026)
analyzer.bind_storm_catalog(catalog)
analyzer.bind_geometry(watershed, domain, region)
is_valid, messages = analyzer.validate()
print(is_valid)
for message in messages:
    print(message)
```

```
True
Warning: The catalog holds 3 storms over 10 record years, below the m ≥ 10·n sizing guidance; the low-AEP end of the frequency curve will be catalog-limited.
```

The analyzer is valid. Its one warning comes from the catalog checks that analyzer validation
includes: the catalog holds fewer than ten storms per record year, so the catalog limits the
rare-AEP end of the frequency curve. `create_analyzer(catalog, watershed, domain, region, ...)` builds
the same object from keyword arguments (`seed` for `prng_seed`, `expected_fingerprint` for
`expected_content_fingerprint`).

### Inputs

| Argument | Type | Meaning |
|---|---|---|
| `catalog` | `StormCatalog` | Storm catalog from `stochastics.catalog` |
| `watershed` | `CellWeightMask` | Rasterized watershed on the catalog grid |
| `domain` | `CellWeightMask` | Rasterized transposition domain on the catalog grid; its area is the domain area in the diagnostics |
| `placement_region` | `ValidPlacementRegion`, optional | Precomputed valid placements. For catalogs with never-observed cells, pass the region computed on a domain reduced by `CellWeightMask.restrict`. None computes the region from the two masks with the default tolerance. |

An analyzer configured with `watershed_polygon` and `domain_polygon` (`stochastics.geometry.Polygon`)
can also `rasterize_and_bind_geometry()` after the catalog is bound; `bind_prepared_kernels(kernels,
domain)` binds restored kernels from the [prepared-kernels cache](../reference/transposition.md#prepared-kernels-cache),
and `bind_sweep(bundle.sweep)` the cached diagnostic sweep.

### Settings

Every setting is a keyword argument of the constructor and a property afterwards.

| Setting | Default | Meaning |
|---|---|---|
| `basin_hit_probability` | `1.0` | Thinning probability `p` in (0, 1] applied to the arrival rate. Keep 1 for spatial catalogs; use a smaller value only for a catalog whose storms are all basin hits, with `p` the fraction of storm arrivals that hit the basin. |
| `strata_count` | `1` | Number of strata, ranked by source basin-average depth, within which the per-storm read samples; from 1 (no stratification) to the storm count |
| `events_per_stratum` | `10000` | Storm events sampled per stratum by the per-storm read |
| `synthetic_years` | `10000` | Years of storm arrivals simulated by the annual-maximum read |
| `min_annual_aep` | `1e-4` | Smallest annual AEP of the reporting grid, greater than 0 |
| `max_annual_aep` | `0.5` | Largest annual AEP of the reporting grid, greater than `min_annual_aep` and less than 1 |
| `aep_grid_nodes` | `200` | Number of log-spaced nodes of the AEP grid, at least 2 |
| `alpha_level_count` | `25` | Number of depth levels of the overlap diagnostic, spaced linearly from the median to the largest storm point depth |
| `minimum_basin_depth` | `0.0` | Basin-average depth below which per-storm events count as non-exceeding without further processing; 0 disables it. The annual-maximum read is never thinned. |
| `flat_tail_slope_tolerance` | `0.01` | Tolerance on the slope of log depth against the standard normal score of the annual non-exceedance probability; the annual-maximum curve counts as flat where its slope stays below it |
| `prng_seed` | `12345` | Master seed from which every sampling stream is derived |
| `max_degree_of_parallelism` | `-1` | Kept for the configuration round trip; results never depend on it |
| `expected_content_fingerprint` | `None` | Content fingerprint of the catalog this configuration expects, compared without regard to case |
| `require_fingerprint_match` | `False` | If True, a fingerprint mismatch raises when the catalog is bound; if False, validation reports it as a warning |

The per-storm read's strata are the depth-rank strata of
[`StormCatalogStratification`](../reference/catalog.md#depth-rank-stratification), and its storm and
placement draws are the selection-table arithmetic shared with the uniform sampling design
([Sampling designs](../reference/transposition.md#sampling-designs)): per stratum and event, one storm
draw from the `"Storms"` stream then one placement draw from the `"Placements"` stream, both derived
from `prng_seed`. The annual-maximum read draws every year's hit count from the `"AnnualHitCounts"`
stream first, then a storm and a placement per hit from `"AnnualStorms"` and `"AnnualPlacements"`.

Settings are stored as given. `validate()` checks them together with the catalog and the geometry,
returning `(is_valid, messages)` where errors start with `Error:` and warnings with `Warning:`.
`run()` validates first and raises `RuntimeError` listing the errors when validation fails; warnings
do not stop a run. `bind_storm_catalog` raises `RuntimeError` for a required fingerprint that does
not match and `bind_geometry` raises `ValueError` for a mask or placement region on a different grid.
The configuration round-trips through `to_dict()` and `StormTranspositionAnalyzer.from_dict`.

## Compute the diagnostics without running

<!-- snippet: skip needs a study's storm catalog -->
```python
diagnostics = analyzer.compute_diagnostics()
print(f"geometric hit probability {diagnostics.basin_hit_probability_geometric:.4f}")
print(f"basin rate {diagnostics.basin_rate:.3f} per year")
print(f"depth ceiling {diagnostics.c_geom_empirical:.2f}, pointwise cap {diagnostics.return_period_cap_point:.1f} years")
```

```
geometric hit probability 0.0458
basin rate 0.300 per year
depth ceiling 29.08, pointwise cap 218.2 years
```

The watershed covers 27.5 of the domain's 600 square units, so the geometric hit probability is
27.5 / 600 = 0.0458 and the pointwise return-period cap is 10 / (27.5 / 600) = 218.2 years. No storm
reaches a basin-average depth above 29.08 at any of its valid placements.

The diagnostics come from the bound catalog, the geometry and the settings; no frequency read is
simulated, so `flat_tail_onset_aep` is NaN. The first call sweeps every valid placement of every
storm (`prepare_sweep()`, which costs time in proportion to the number of storms, their placements
and the watershed cells); later calls reuse that sweep until the catalog, the geometry or
`alpha_level_count` changes, and the prepared-kernels cache stores it. A sweep restored from the
cache (`bind_sweep`) is never replaced by a silent sweep: once a re-bind or a changed
`alpha_level_count` discards it, `compute_diagnostics()` refuses with "explicitly rebuild the
preparation bundle" until `bind_prepared_kernels` binds a current preparation. Unlike `run()`,
`compute_diagnostics()` does not validate the settings first.

Areas are in squared CRS units, depths in the catalog's depth unit, and rates per year. The
`CredibleRangeDiagnostics` fields are in snake case; `to_dict()` (or
`compute_diagnostics(analyzer)`) returns the dictionary with the keys below.

| Key | Field | Meaning |
|---|---|---|
| `basin_area` | `basin_area` | Rasterized watershed area |
| `domain_area` | `domain_area` | Rasterized transposition-domain area |
| `p_hit_geometric` | `basin_hit_probability_geometric` | Geometric basin hit probability, `basin_area / domain_area` |
| `record_years` | `record_years` | Catalog record length, in years |
| `storm_count` | `storm_count` | Number of catalog storms |
| `grid_crs_token`, `grid_rows`, `grid_columns` | the same | CRS token and dimensions of the catalog grid |
| `arrival_rate` | `arrival_rate` | Catalog arrival rate, in storms per year |
| `arrival_rate_source` | `arrival_rate_source` | Rate provenance: `"RecordCount"`, `"Calibrated"`, or `"UserSpecified"` |
| `exposure_sum` | `exposure_sum` | Sum over storms of `1 / exposure_years`, in storms per year |
| `rate_coherence_delta` | `rate_coherence_delta` | Relative gap `abs(arrival_rate - exposure_sum) / arrival_rate` |
| `basin_rate` | `basin_rate` | The analyzer's annualizing basin rate, in events per year (see [below](#the-annualizing-basin-rate)) |
| `max_storm_exposure_years` | `max_storm_exposure_years` | Exposure years of the storm with the largest source basin-average depth |
| `aep_min_point` | `aep_min_point` | Pointwise AEP floor, `p_hit_geometric / record_years` |
| `t_cap_point` | `return_period_cap_point` | Pointwise return-period cap, `record_years / p_hit_geometric`, in years |
| `t_cap_weighted` | `weighted_return_period_cap` | Exposure-weighted return-period cap, `exposure_sum / (arrival_rate * p_hit_geometric * a_max)` with `a_max = 1 / max_storm_exposure_years`, in years |
| `t_cap_exposure_window` | `exposure_window_return_period_cap` | Exposure-window return-period cap, `max_storm_exposure_years / p_hit_geometric`, in years; equal to `t_cap_weighted` when `arrival_rate` equals `exposure_sum` |
| `weighted_floor_aep` | `weighted_floor_aep` | Exposure-weighted AEP floor, `1 / t_cap_weighted` |
| `c_geom` | `c_geom_empirical` | Geometry-aware depth ceiling: the largest basin-average depth any storm reaches at any of its valid placements |
| `c_geom_storm`, `c_geom_placement` | `c_geom_storm_index`, `c_geom_placement_index` | Catalog index of the storm and the placement index that attain `c_geom` |
| `per_storm_best_depths` | the same | float64 array: each storm's largest basin-average depth over its valid placements |
| `per_storm_best_placements` | the same | int32 array: the placement index attaining each storm's best depth |
| `per_storm_valid_placement_counts` | the same | int32 array: the number of valid placements of each storm |
| `point_depth_max` | `point_depth_max` | Largest storm-total depth at any single cell of any storm |
| `point_depth_max_storm` | `point_depth_max_storm_index` | Catalog index of the storm that attains `point_depth_max` |
| `alpha_levels` | the same | float64 array: the ascending depth levels `z` of the overlap diagnostic |
| `alpha_values` | the same | float64 array: the overlap diagnostic at each level, NaN where no storm qualifies |
| `alpha_qualifying_storm_counts` | the same | int32 array: the number of storms behind each overlap value |
| `beta_ceiling_mean` | the same | Mean of the minimum representable AEP, `basin_rate / (storm_count + 1)` |
| `beta_ceiling_median` | the same | Median of the minimum representable AEP |
| `beta_ceiling_lower05` | the same | 5 percent quantile of the minimum representable AEP |
| `beta_ceiling_upper95` | the same | 95 percent quantile of the minimum representable AEP |
| `flat_tail_onset_aep` | the same | Largest annual AEP below which the annual-maximum curve stays flat; NaN without a run or when no flat tail is found |
| `flat_tail_slope_tolerance` | the same | Slope tolerance used for the flat-tail onset |
| `content_fingerprint` | the same | SHA-256 content fingerprint of the catalog |
| `master_seed` | the same | The analyzer's master seed |

The overlap diagnostic at depth `z` averages, over the storms whose point depth exceeds `z` and that
have at least one favorable placement, the fraction of favorable placements whose basin-average depth
reaches `z`; a favorable placement puts the storm's peak cell inside the watershed. The linearized
minimum representable AEP is `basin_rate * U`, where `U`, the exceedance probability of the catalog's
largest storm under the parent distribution, follows a Beta(1, `storm_count`) distribution. Its
coefficient of variation is close to 1, so read the quantiles rather than a single value. The
closed forms are the module's ceiling predictors (`aep_min_point`, `beta_ceiling_quantile`,
`weighted_return_period_cap`, ...).

### Predict the chance of improving on the record

Whether SST says anything beyond the observed basin-average record depends on how often a
transposed storm exceeds it. `improvement_exceedance_fractions(kernels, threshold)` enumerates every
valid placement of every storm and returns each storm's fraction of placements above the threshold;
`predicted_improvement_aep(rate, fractions, storm_weights)` turns them into the annual probability
`1 - exp(-rate * sum(q_j * zeta_j))`, with `q_j` the normalized selection weights (uniform when
omitted). Pass the analyzer's selection weights to match its exposure-weighted storm draws. The
[credible-range reference](../technical-reference/credible-range.md) derives the predictor and every
limit above.

<!-- snippet: skip needs a study's storm catalog and observed record -->
```python
import numpy as np

from stochastics.transposition.analyzer import improvement_exceedance_fractions, predicted_improvement_aep
from stochastics.transposition.selection import build_selection_table

kernels = analyzer.prepare_kernels()
fractions = improvement_exceedance_fractions(kernels, observed_record_maximum)
weights = np.diff(build_selection_table(catalog, range(len(catalog.storms))), prepend=0.0)
aep = predicted_improvement_aep(analyzer.resolve_basin_rate(), fractions, storm_weights=weights)
print(f"Annual probability of exceeding the record: {aep:.4f}")
```

## Run both frequency reads

<!-- snippet: skip needs a study's storm catalog -->
```python
import numpy as np

result = analyzer.run()
aep = result.annual_aep_grid
for return_period in (10, 100, 1000):
    target = np.log(1.0 / return_period)
    per_storm = np.interp(target, np.log(aep), result.per_storm_depths)
    annual_maximum = np.interp(target, np.log(aep), result.ams_depths)
    print(f"{return_period:>4}-year depth: per-storm read {per_storm:.2f}, "
          f"annual-maximum read {annual_maximum:.2f}")
```

```
  10-year depth: per-storm read 24.57, annual-maximum read 24.59
 100-year depth: per-storm read 26.52, annual-maximum read 26.53
1000-year depth: per-storm read 28.02, annual-maximum read 27.94
```

The analyzer estimates the same curve in two ways:

- The **per-storm read** weights sampled storm events and converts their exceedance probability to
  annual AEP with the Poisson arrival model, through the
  [total-probability assembler](../reference/analyzer.md#total-probability-assembler).
- The **annual-maximum read** simulates `synthetic_years` years of storm arrivals directly and reads
  the sorted annual maxima.

Both are reported on the log-spaced grid `annual_aep_grid`, which ascends from `min_annual_aep` to
`max_annual_aep`; the example interpolates between grid nodes in log AEP. At the smallest AEPs of the
grid, both reads hold the depth ceiling `c_geom`, because three storms cannot represent rarer depths.
Runs are deterministic: the same catalog, geometry and settings reproduce the same results, bit for
bit, on Linux as on Windows. Arrays are read-only; `to_dict()` (or `run_analyzer(analyzer)`)
returns independent copies under the keys below, in the catalog's depth unit.

| Key | Field | Meaning |
|---|---|---|
| `annual_aep_grid` | the same | float64 array of annual AEPs, log-spaced and ascending |
| `per_storm_depths` | the same | float64 array of the per-storm read's depth at each AEP, NaN where the read is undefined |
| `per_storm_annual_aep_se` | `per_storm_annual_aep_standard_errors` | float64 array of the delta-method standard error of the annual AEP at each per-storm depth, NaN where the read is undefined |
| `ams_depths` | the same | float64 array of the annual-maximum read's depth at each AEP, interpolated between Weibull plotting positions `r / (Y + 1)` in standard normal score, where `Y` is the number of synthetic years |
| `ams_clamp_flags` | the same | int32 array describing each annual-maximum depth: 0 when interpolated; 1 when `1 - aep` is at or below `1 / (Y + 1)`, so the smallest annual maximum is held; 2 when `1 - aep` is at or above `Y / (Y + 1)`, so the largest annual maximum is held |
| `sorted_annual_maxima` | the same | float64 array of the synthetic annual maxima in ascending order, exactly 0 for years without a basin hit |
| `max_annual_maximum` | the same | Largest synthetic annual maximum |
| `zero_hit_year_count` | the same | Number of synthetic years without a basin hit |
| `synthetic_years` | the same | Number of synthetic years simulated |
| `basin_rate` | the same | Annualizing basin rate, in events per year |
| `max_estimable_annual_aep` | the same | Largest annual AEP the per-storm read can estimate, `1 - exp(-basin_rate)` |
| `events_per_stratum` | the same | int32 array of sampled events per stratum |
| `stratum_masses` | the same | float64 array of each stratum's nominal probability mass |
| `stratum_raw_weight_means` | the same | float64 array of each stratum's mean raw sampling weight, exactly 1 under uniform placement sampling |
| `stratum_effective_sample_sizes` | the same | float64 array of each stratum's effective sample size, `sum(w) ** 2 / sum(w ** 2)` over its event weights `w` |
| `stratum_max_weight_shares` | the same | float64 array of each stratum's largest single-event share of its total weight |
| `run_level_effective_sample_size` | the same | Effective sample size over all per-storm events |
| `skipped_event_mass` | the same | Probability mass counted as non-exceeding because of `minimum_basin_depth`, 0 when that threshold is off |
| `diagnostics` | the same | The diagnostics (a `CredibleRangeDiagnostics`, or its dictionary), including the flat-tail onset measured on this run |

## The annualizing basin rate

Every AEP the analyzer reports is annualized at the basin rate, in events per year. The rate depends
on the catalog's arrival-rate provenance:

| Catalog rate provenance | Basin rate |
|---|---|
| Record count (the default) | `lambda_basin = p * sum(a)`, where `a_i = 1 / exposure_years_i` over the storms |
| Calibrated or user-specified | `lambda_basin = p * lambda`, where `lambda` is the catalog's `arrival_rate` |

Here `p` is `basin_hit_probability`. Keep `p = 1` for spatial catalogs, where a placement that misses
the watershed simply produces a small basin-average depth. When every storm's exposure years equal the
record length, `sum(a)` is the storm count divided by `record_years`, the default arrival rate: the
example catalog gives `1 * 3 * (1 / 10) = 0.3` events per year. `analyzer.resolve_basin_rate()` returns
the value.

The per-storm read cannot estimate AEPs above `1 - exp(-lambda_basin)`, about 0.26 for the example
catalog. Validation warns when `max_annual_aep` exceeds that value, and grid nodes above it hold the
bottom of the curve. The examples on this page therefore set `max_annual_aep=0.1`.

## Calibrate the arrival rate

An anchor pairs a return period `T`, in years, with the observed basin-average depth `Q_T` of that
return period. The calibration estimates `pi_u`, the probability that a basin hit exceeds `Q_T`, and
solves `-log(1 - 1/T) = rate * p * pi_u` for the rate. By default (`method="exact_enumeration"`)
`pi_u` is the exact weighted survival of the nominal pair measure
([`TranspositionDepthTable`](../reference/transposition.md#depth-tables), at a critical duration when
one is set); with `method="monte_carlo"` it is the fraction of `simulated_hits` basin hits exceeding
the anchor, each hit drawing a storm with probability proportional to `1 / exposure_years` and a
placement uniformly from the storm's valid placements. The calibrated rate is the median of the
feasible per-anchor rates, and the verification reads the anchors' quantiles off an annual-maximum
series at that rate (the exact pair measure, or a simulated record).

<!-- snippet: skip needs a study's storm catalog -->
```python
from stochastics.transposition.rate import ArrivalRateCalibrator

calibrator = ArrivalRateCalibrator(anchor_return_periods=[10.0, 20.0], anchor_depths=[24.3, 25.0],
                                   method="monte_carlo", prng_seed=7)
calibration = calibrator.calibrate(analyzer)
print(f"calibrated rate {calibration.calibrated_rate:.4f} per year")
print(calibration.anchor_feasible, calibration.anchor_severities)
for message in calibration.messages:
    print(message)
```

```
calibrated rate 0.2309 per year
[ True  True] [0.4469  0.22686]
Across-anchor spread of λ_T: [0.226, 0.236]/yr, relative spread 0.042 of the median — the implied goodness-of-fit (large spread indicates catalog defects, not rate error).
```

Both anchors are feasible, with `pi_u` of about 0.45 and 0.23. The calibrated rate, about 0.231 storms
per year, is below the catalog's record-count rate of 0.3, and the only message reports how far the
per-anchor rates spread around their median. `calibrate_arrival_rate(analyzer, periods, depths, ...)`
is the keyword form returning the record and a summary dictionary.

An anchor is infeasible when its observed exceedance rate `-log(1 - 1/T)` reaches the analyzer's basin
rate, so the catalog cannot reproduce it: the calibration raises `RuntimeError` naming the minimum
anchorable return period, as it does for an anchor of zero severity (no anchor is ever dropped
silently). The messages warn when an anchor's `pi_u` is 0.8 or more, which places the anchor near the
smallest depths the catalog represents, and when the calibrated rate exceeds the catalog's own rate,
which means the anchors call for storms the catalog does not contain: extend the catalog rather than
raise the rate.

The calibration is a frozen record that applies only to the catalog it was computed on. `apply_to`
returns a new catalog that shares the storms and carries the calibrated rate:

<!-- snippet: skip needs a study's storm catalog -->
```python
calibrated = calibration.apply_to(catalog)
print(calibrated.arrival_rate, calibrated.arrival_rate_source)
print(calibrated.content_fingerprint != catalog.content_fingerprint)
calibrated_analyzer = StormTranspositionAnalyzer(max_annual_aep=0.1, prng_seed=2026)
calibrated_analyzer.bind_storm_catalog(calibrated)
calibrated_analyzer.bind_geometry(watershed, domain, region)
print(calibrated_analyzer.compute_diagnostics().basin_rate)
```

```
0.23092984444590894 calibrated
True
0.23092984444590894
```

The new catalog declares `calibrated` provenance, so its basin rate is `p * lambda`, and because the
arrival rate is part of the catalog's content, its fingerprint differs from the original's. `apply_to`
raises `RuntimeError` for any other catalog; `apply_to(analyzer, calibrator)` additionally requires the
whole calibration context (catalog, geometry, duration, anchors, units, method and source identity) to
match the record's `context_fingerprint`. `calibration.to_dict()` is the JSON record
(`stochastics.transposition.arrival-rate-calibration` 1.0) to store with your run configuration, and
`ArrivalRateCalibration.from_dict` restores it. To carry a calibrated rate to fewer storms, use
`StormCatalog.truncate_to_top`, which keeps the deepest storms and rescales the rate so that the
catalog's storm exceedance rate is unchanged at and above the smallest kept source basin-average depth.

| Record field | Meaning |
|---|---|
| `calibrated_rate` | Calibrated arrival rate, in storms per year |
| `catalog_arrival_rate` | The catalog's own operative arrival rate at calibration time |
| `catalog_fingerprint` | Content fingerprint of the original input catalog at calibration time, before applying the new rate |
| `basin_hit_probability` | Thinning probability `p` that was used |
| `simulated_hits` | Number of simulated basin hits (0 for exact enumeration) |
| `anchor_return_periods`, `anchor_depths` | The anchors |
| `anchor_severities` | `pi_u` per anchor |
| `anchor_relative_standard_errors` | Binomial relative standard error of each anchor's rate, `sqrt((1 - pi_u) / (M * pi_u))` (0 for exact enumeration) |
| `anchor_rates` | The per-anchor rates |
| `anchor_feasible` | All True for a new calibration |
| `anchor_aep_residuals` | Model AEP minus observed AEP at each anchor |
| `verification_return_periods`, `verification_residuals` | The verification reads and the quantile minus the anchor depth at each |
| `verification_years` | Length of the simulated verification record (0 for exact enumeration) |
| `evaluated_pair_count` | Pairs of the exact enumeration (0 for Monte Carlo) |
| `method`, `exceedance_convention`, `critical_duration_hours`, `depth_units`, `anchor_source_identity`, `context_fingerprint`, `prng_seed` | The complete numerical and observational binding |
| `messages` | Feasibility and diagnostic messages |

`anchor_rate_spread` is a property of the record object, not a field: `(max - min) / calibrated_rate`
over the feasible rates, where a large spread points to catalog defects rather than to rate error.

The calibrator uses the analyzer's bound catalog, geometry and `basin_hit_probability`, but not its
seed, and it does not modify the analyzer. `simulated_hits` (default 100,000; 10,000 to 100,000 is
typical) and `verification_years` (default 10,000) size the two Monte Carlo simulations; exact
enumeration ignores them.

## Known limitation

The nominal-occurrence grid of a catalog does not influence the analysis yet: the analyzer and the
calibrator sample each storm's valid placements uniformly.
