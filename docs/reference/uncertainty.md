# Rainfall uncertainty classes

The rainfall-uncertainty classes of storm transposition. The dictionary functions of [`stochastics.uncertainty.uq`](uq.md) and
[`stochastics.uncertainty.exact_curve`](exact-curve.md) run on these objects.

| Module | Classes |
|---|---|
| `uncertainty.exact_curve` | `ExactRainfallMeasure`, `ExactRainfallFrequencyCurve` |
| `uncertainty.bootstrap` | `CompleteYearRainfallBlocks`, `CompleteYearRainfallBootstrap`, `RainfallBootstrapReplicate`, `RainfallBootstrapResult` |
| `uncertainty.jackknife` | `CircularYearRainfallJackknife`, `RainfallJackknifeDeletion`, `RainfallJackknifeIntervals`, `RainfallJackknifeResult`, `RainfallYearInfluenceResult` |
| `uncertainty.smaller_sample` | `CompleteYearRainfallSmallerSample`, `RainfallSmallerSampleReplicate`, `RainfallSmallerSampleResult`, `RainfallSmallerSampleSelection` (module functions), `RainfallSampleSizeSelectionResult`, `RainfallNormalizedRoots`, `RainfallRootAssumptions` |
| `uncertainty.beta_intervals` | `RainfallCatalogExposure` (`analyze`, `from_curve`), `RainfallCatalogExposureResult`, `RainfallCatalogBetaIntervals` |
| `uncertainty.fitted_parent` | `FixedThresholdRainfallParent`, `RainfallParentRefit`, `RainfallParentBootstrapResult`, `RainfallParentObservationAssumptions` |
| `catalog.observation` | `CatalogObservationYear`, `CatalogObservationHistory` |
| `uncertainty.laws` | none (the count and storm laws of each replicate) |
| `uncertainty.batched` | none (every replicate of a run read at once) |

Conventions shared by every module:

- **Tokens.** Exceedance conventions `"strict"` / `"inclusive"`; rate policies `"record_count"` /
  `"scale_catalog_rate"` (`RATE_POLICIES`); sampling modes `"with_replacement"` /
  `"without_replacement"`; root statistics `"intensity"`, `"annual_aep"`, `"depth"`,
  `"log_depth"`; coverage `"complete"`, `"partial"`, `"unobserved"`; jackknife statuses
  `JACKKNIFE_STATUSES` (integer codes). The PascalCase names are accepted in place of
  the rate-policy, sampling-mode, root-statistic and coverage tokens (the exceedance conventions take the
  tokens only, as the depth table does), and the dictionary layer writes them in product metadata
  (`"RecordCount"`, `"Strict"`).
- **Arrays.** Row copies are 2-D or 3-D NumPy arrays (`copy_depth_rows` is
  `(Q, 4)`, a bootstrap result's `(replicates, Q, 4)`); year labels and counts are `int32`, values
  `float64`; returned views are read-only, `copy_*` returns new arrays. A missing value is .NET's
  negative quiet NaN (`0xFFF8000000000000`), so saved products carry the same bits on every platform.
- **Exceptions.** A missing argument raises `TypeError`, an invalid one `ValueError`, a call in the wrong
  state `RuntimeError`, an unsupported option `NotImplementedError`; checked overflow → `OverflowError`; with the
  Python argument names.
- **Streams.** Year selections draw `stochastics.random.MersenneTwister(seed)`, `Next(n)` per year (a
  partial Fisher-Yates `j + Next(n - j)` without replacement); the parametric parent draws its Poisson
  count by the inverse CDF of `NextDouble()` and GPD marks the same way. No `DeriveSeed` is involved.
- **Fingerprints.** Every identity is the lower-case SHA-256 of a .NET `BinaryWriter`-layout stream
  (7-bit-length UTF-8 strings, little-endian integers, raw doubles, one-byte booleans), byte for byte.
- **No equivalent record length.** No class computes or reports an equivalent record length: the Beta intervals take the
  effective event count as an input, and conversions of an effective count into equivalent
  record years and effective exceedances are deliberately absent. `tests/uncertainty/test_surface.py` pins it.

## Year blocks: water years and partial years

A history's years start on the first of its start month (`CatalogObservationYear(start_month=...)`): 1, the calendar
year of the reference class, bit for bit, or any other month, a water year named by the year it ends in (10, the
North American water year, October `y - 1` to September `y`). `make_observation_history` and the SST runner default to
the October water year; a history built directly from `CatalogObservationYear` defaults to the calendar year. Every
resampler, the exact curve's year rows, the fitted parent and `postprocess.table.CatalogYears.from_history` place a
storm in the history's year it starts in (`CatalogObservationHistory.year_of_ticks`), and the history's fingerprint
names its start month when it is not January.

A history's partial years are refused (the reference behaviour) unless the resampler takes
`partial_years="fractional"`: every observed year is then a block, a partial one weighing its observed share of the
year (`CatalogObservationYear.observed_fraction`, `CompleteYearRainfallBlocks.year_fractions`). The catalog's record
years must be the history's observed years (within `RECORD_YEARS_TOLERANCE`, a record stated to three decimals), a
replicate's record is its drawn blocks' observed years `sum_y m_y f_y`, and its rate is the drawn storms over that
record (scaled by the rate policy). A record of basin storms (`RecordStorms`, its own `start_month`, the history's)
covers the complete years only: a drawn partial year adds no record row.

## Count laws and the seasonal storm law

The classes annualize with the Poisson link and refuse a selection-weighted catalog by default. Beyond it, an exact curve may carry a count law
(`ExactRainfallFrequencyCurve(arrivals=...)`, read as `AEP = 1 - G(1 - S)`, the water-year-coupled law through the survival
split by each pair's reference-scale depth class) and a catalog may carry the seasonal storm law's selection weights.
The resamplers then read each replicate through its own law, under two policies:

| Policy | `refit` (the default) | held |
|---|---|---|
| `count_law` | the study's count-law fit (`stochastics.transposition.arrivals.record_count_law`) re-run on the replicate's record years, read at the replicate's rate | `fixed-shape`: the shape held, the mean moved to the replicate's rate |
| `selection_weights` | the seasonal fit (`stochastics.catalog.seasonal.fit_seasonal_selection_weights`) re-run on the replicate's storms and observed dates, normalized over the mass above its threshold | `fixed`: the catalog's weights |

A held policy makes the band conditional on the held parameters, and the blocks record it (`law_record["uncertainty"]`).
The record is the study's basin storms by year (`RecordStorms`), labelled by the history's start month and paired with
the history's complete years label for label; a record of other years or another start month is refused. A replicate that cannot be refit as it stands (no record storm in
its years, a rate above what its law holds: an empirical record's mean count or binomial trials, observed dates no
tilt of its storms reaches) reads the Poisson boundary, its law at that bound or the held weights, and is counted. Under selection weights the
replicate rate is the selection mass a year times `lambda / (sum s / n)`, which is the storm-count rate when every weight
is one.

::: stochastics.uncertainty
    options:
      members: false

::: stochastics.uncertainty.laws

## Batched replicate reads

Every replicate of a run can be read at once: its survival is a multiplicity-weighted sum of per-year (per-class,
or, under refit weights, per-storm) tail sums, and its quantiles a bisection over the catalog's atoms run for every
replicate and AEP together. The sequential reads stay the reference; the batched read equals them to about 1e-12 in AEP
and atom for atom in the quantiles under every count law and selection policy (`tests/uncertainty/test_batched.py`).
`CompleteYearRainfallBootstrap.run_quantiles` uses it.

::: stochastics.uncertainty.batched

## Complete-year bootstrap

::: stochastics.uncertainty.bootstrap

## Circular jackknife

::: stochastics.uncertainty.jackknife

## Smaller samples, normalized roots and size selection

::: stochastics.uncertainty.smaller_sample

## Catalog exposure and Beta intervals

**This section is a research reference, not the product.** The package's Beta limits are the annual-scale order-statistic law of
`stochastics.postprocess.uncertainty.beta` ([the post-processor](postprocess.md)); no product reads these intervals.

The event-scale Beta limits of an unpublished research implementation (no public reference; its values are
reproduced from the anchors `tests/fixtures/inputs/sst-forcing-uq/serra_anchors.txt`, method `serra-anchors-v3`)
invert on the exact event measure. The Beta quantiles come
from `pynumerics.distributions.Beta`, which reproduces RMC.Numerics 2.2.0 bit
for bit, its recorded defect included (one or two ulps below an integer shape the incomplete beta returns twice the true CDF, and the inverse
inverts that CDF); a Beta interval is exposed to it only when `(N_eff + 1) p` or
`(N_eff + 1)(1 - p)` lands on such a value.

::: stochastics.uncertainty.beta_intervals

## Fixed-threshold parent

::: stochastics.uncertainty.fitted_parent

## References

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1-26.
  doi:10.1214/aos/1176344552.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
  doi:10.1007/978-1-4899-4541-9.
- Quenouille, M. H. (1949). Approximate tests of correlation in time-series. *Journal of the Royal Statistical
  Society B*, 11(1), 68-84. doi:10.1111/j.2517-6161.1949.tb00023.x.
- Quenouille, M. H. (1956). Notes on bias in estimation. *Biometrika*, 43(3-4), 353-360.
  doi:10.1093/biomet/43.3-4.353.
- Tukey, J. W. (1958). Bias and confidence in not-quite large samples (abstract). *Annals of Mathematical
  Statistics*, 29(2), 614. doi:10.1214/aoms/1177706647.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
  Statistics*, 17(3), 1217-1241. doi:10.1214/aos/1176347265.
- An unpublished research implementation (the event-scale Beta and the jackknife report recipe), with no public
  reference; its values are reproduced from the committed anchors only.
