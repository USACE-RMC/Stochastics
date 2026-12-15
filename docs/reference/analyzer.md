# Depth-frequency analyzer, rate calibration and the assembler

`stochastics.transposition.analyzer`, `stochastics.transposition.rate` and
`stochastics.transposition.assembler` hold `StormTranspositionAnalyzer` (with
`StormTranspositionAnalyzerResult`, `CredibleRangeDiagnostics` and `CeilingPredictors`),
`PoissonGpdMapping`, `ArrivalRateCalibrator` (with `ArrivalRateCalibration`) and
`TotalProbabilityAssembler`: the per-storm and synthetic-year reads, the geometry-only diagnostics, the
ceiling predictors, the Poisson-GPD round trips and the arrival-rate calibrations. The
[guide](../guides/analyzer.md) walks through a run; [Determinism](../determinism.md) lists the
reduction orders.

Conventions:

- Every draw descends from the master seed through `stochastics.random.derive_seed`: the
  `"Storms"` and `"Placements"` streams of the per-storm read (per stratum, per event, one storm
  draw then one placement draw through the selection tables of
  [`stochastics.transposition.selection`](transposition.md#selection-tables)) and the
  `"AnnualHitCounts"`, `"AnnualStorms"` and `"AnnualPlacements"` streams of the annual-maximum read
  (every year's hit count first, by inverse CDF of one uniform through a Poisson table, then a storm
  and a placement draw per hit in year order); the calibrator's `"CalibrationStorms"`,
  `"CalibrationPlacements"`, `"CalibrationVerification"` and `"CalibrationVerificationHitCounts"`,
  `"...Storms"`, `"...Placements"` streams are its own. Each is a `MersenneTwister` generator consumed in
  that order, so the event sets, hit counts and sorted annual maxima are bit for bit the same on every platform.
- The annualizing rate is `lambda_basin = p * operative_rate`: the thinning probability
  `basin_hit_probability` (1 for spatial catalogs) times the exposure aggregate of a record-count
  catalog or the declared rate of a calibrated or user-specified one. Annual AEPs above
  `1 - exp(-lambda_basin)` cannot arise from the per-storm read; validation warns and those nodes
  hold the curve bottom.
- The per-storm levels are the assembler's levels at the per-storm exceedance of each grid AEP,
  interpolated in AS241 Z space over the merged-tie support;
  the annual-maximum quantiles interpolate linearly in AS241 Z between adjacent sorted maxima at
  Weibull positions, with clamp flags `0` interior, `1` below the support and `2` above it
  (`QUANTILE_CLAMPS`).
- The diagnostics' `arrival_rate_source` carries the PascalCase name (`"RecordCount"`,
  `"Calibrated"`, `"UserSpecified"`, `ARRIVAL_RATE_SOURCE_NAMES`); the ceiling predictors evaluate
  .NET's `double.ExpM1` and `double.LogP1` as the plain `exp(x) - 1` and `log(1 + x)` they are.
- The assembler's sorts replay .NET's introsort whenever a span holds tied values (`sort_pairs`),
  because the order of tied values decides the rounding of the suffix sums and merged-tie weights
  when their post-policy weights differ; a span without ties goes through NumPy's sort.
- The calibration record is a JSON dictionary (`stochastics.transposition.arrival-rate-calibration`
  1.0, `ArrivalRateCalibration.to_dict` / `from_dict`); its context
  fingerprint is the SHA-256 of the `CalibrationContext` XML text (the `G17` number text). Method and
  convention tokens are `"exact_enumeration"` / `"monte_carlo"` and `"strict"` / `"inclusive"`; the
  PascalCase names are accepted and reported by `method_name` and `exceedance_convention_name`.
- The count laws of `stochastics.transposition.arrivals` (negative binomial, binomial, empirical and
  water-year-coupled; contracts Section 30.3) are fitted to water-year class counts. Their diagnostics draw named
  PCG64 streams (`stochastics.random.generator(seed, stream)`) of their own: `bootstrap_arrival_fits`
  resamples whole water years from `ArrivalFit:Bootstrap` (`ARRIVAL_BOOTSTRAP_STREAM`) and records the master seed
  and stream on its `ArrivalBootstrap` (`seed`, `stream`); `iid_mark_test` draws its Gamma frailties and Poisson
  class counts from `ArrivalFit:IidMarkTest` (`IID_MARK_TEST_STREAM`) and returns `generator`, `seed` and `stream`
  with its statistic. Both streams are rows of `stochastics.streams.REGISTRY`.
- The analyzer's configuration round-trips through `to_dict` / `from_dict` (the polygons as ring
  lists); `max_degree_of_parallelism` is kept for the round trip and has no effect on results. Argument errors raise `ValueError` or `TypeError`, and a call in the wrong state
  `RuntimeError`.
- `predicted_improvement_aep` and `improvement_exceedance_fractions` (the probability that SST
  improves on an observed basin-average record, from exact per-storm placement fractions): the unit tests pin them against the closed
  form and a simulated synthetic-year read. The
  [credible-range reference](../technical-reference/credible-range.md) derives them with the ceilings.
- The keyword surface stays: `create_analyzer`, `run_analyzer`,
  `compute_diagnostics`, `calibrate_arrival_rate`, `result_to_dict` and `diagnostics_to_dict`
  return the same dictionaries over the pure objects.

<!-- snippet: skip needs a study's storm catalog -->
```python
from stochastics.transposition.analyzer import StormTranspositionAnalyzer
from stochastics.transposition.prepared import load_prepared_bundle, save_prepared
from stochastics.transposition.rate import ArrivalRateCalibrator

analyzer = StormTranspositionAnalyzer(strata_count=3, events_per_stratum=20000, synthetic_years=20000,
                                      min_annual_aep=1e-4, prng_seed=2026)
analyzer.bind_storm_catalog(catalog)
analyzer.bind_geometry(watershed, domain, region)
is_valid, messages = analyzer.validate()
result = analyzer.run()                       # both reads on result.annual_aep_grid, result.diagnostics
save_prepared(analyzer.prepare_kernels(), "catalog.prepared.npz", sweep=analyzer.prepare_sweep())

calibrator = ArrivalRateCalibrator(anchor_return_periods=[2.0, 5.0, 10.0], anchor_depths=observed,
                                   critical_duration_hours=72.0, exceedance_convention="inclusive")
calibration = calibrator.calibrate(analyzer)  # exact enumeration by default
calibrated_catalog = calibration.apply_to(catalog)
record = calibration.to_dict()                # stochastics.transposition.arrival-rate-calibration 1.0

bundle = load_prepared_bundle("catalog.prepared.npz", catalog, watershed, region)
again = StormTranspositionAnalyzer(prng_seed=2026)
again.bind_prepared_kernels(bundle.kernels, domain)
again.bind_sweep(bundle.sweep)                # the diagnostics without a placement sweep
```

## Analyzer, diagnostics and ceiling predictors

::: stochastics.transposition.analyzer

## Poisson-GPD mapping and arrival-rate calibration

::: stochastics.transposition.rate

## Total-probability assembler

::: stochastics.transposition.assembler
