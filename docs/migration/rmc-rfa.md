# RMC-RFA (volume-frequency simulation, Mode 1)

RMC-RFA 1.1 simulates reservoir stage frequency: it samples inflow volumes from a volume-frequency curve,
stratified on AEP, with a season, a starting pool and a hydrograph pattern for each event, routes each event through
the reservoir, and builds expected, median and percentile stage-frequency curves over a parametric bootstrap of the
curve. In Stochastics the same sampling is the volume-frequency recipe ([Mode 1](../guides/volume-recipes.md);
[technical reference](../technical-reference/volume-frequency.md)). The model that routes the events, and the
post-processor, take the rest.

## Where each part of RFA lives

| RMC-RFA | Stochastics |
|---|---|
| Volume-frequency curve (log moments of Log Normal or Log Pearson Type III; Gumbel; GEV) | `stochastics.frequency.curve.FrequencyCurve` with variable `AverageFlow` or `Volume` (`stochastics.frequency.enums.FrequencyVariable`) |
| Parametric bootstrap at the effective record length, method-of-moments refit | `FrequencyCurve` with `FrequencyUncertaintyMethod.BOOTSTRAP` and `estimation_method="MethodOfMoments"` (RMC.Numerics `BootstrapAnalysis`) |
| Bounds on the input curve | `stochastics.frequency.expected.summarize_ensemble` |
| Stratified AEP sampling (Gumbel bins between the skip AEP and 1e-8) | `stochastics.sampling.stratify.MagnitudeStratification` |
| Season of occurrence (a monthly PMF) | the recipe's `seasonality`; an uncertain seasonality is `stochastics.knowledge.sources.SeasonalitySource` |
| Seasonality analysis of a daily flow record | `stochastics.records.seasonality.flood_seasonality` |
| Starting pool by month | the model slot `StartingPool:{token}` (one uniform per event); `stochastics.apply.pool.starting_pool` turns it into an elevation for a model that does not sample pools itself |
| Starting-stage duration analysis of a daily pool record | `stochastics.records.pool_duration.pool_duration` |
| Hydrograph patterns, weighted pick, scaled to the critical-duration mean | `stochastics.hydrograph_preparation.prepare_hydrograph_patterns`; the recipe's pattern draw; `stochastics.apply.hydrograph.write_volume_event` |
| The three run types: full uncertainty, expected only, median only | `stochastics.recipe.volume.generate_volume_frequency` with `mode="FullUncertainty"`, `"Predictive"` or `"PointEstimate"` |
| Reservoir routing (Modified Puls) | the model that routes the recipe; Stochastics never routes |
| Stage-frequency curve by total probability | `stochastics.postprocess.assemble.assemble` |
| Expected, median and percentile curves over realizations | `stochastics.postprocess.uncertainty.ensemble.summarize_curves` and `expected_curve`; extra band levels with `assemble(band_percentiles=)` |
| Realization traces | `stochastics.postprocess.traces.write_realization_curves` |
| Empirical frequency curve of observed annual maxima | `stochastics.postprocess.overlay.empirical_overlay` (plotting positions Weibull, `rfa-median`, Gringorten, Hazen) |

## Convention differences

Stochastics redesigns RFA's driver rather than emulating it, so a study run both ways agrees in distribution, not
event by event:

- **Within-bin draws.** RFA places each bin's events on a fixed, equally weighted grid in the Gumbel variate, which
  overshoots the bin by one step and routes a bin of zero mass. Stochastics draws within each bin by a declared rule
  (`stochastics.sampling.stratify.WITHIN_BIN_RULES`; default `stratified_in_probability`) and weights each event by
  its bin's mass.
- **Median only.** RFA's "Median only" run uses the point-estimate parameters. `PointEstimate` with an uncertain curve
  uses the curve's tabulated mean curve; give a certain curve to reproduce RFA's run. The median of the realizations
  is the 50th percentile of a `FullUncertainty` run, as in RFA's full run.
- **Percentiles.** RFA takes percentiles of the non-exceedance probability at a fixed stage; Stochastics takes
  percentiles of the level at a fixed AEP. For monotone curves the two agree up to grid interpolation.
- **Exceedance.** RFA counts responses at or above a level; the post-processor counts strictly above, with weights,
  and reports Monte Carlo standard errors.
- **Patterns finer than the routing step.** RFA block-averages them; Stochastics interpolates linearly.
- **Pattern eligibility.** RFA lets every pattern serve every month; Stochastics also accepts month-eligible pattern
  pools.
- **Random streams.** RFA's seeds are not reproduced: its sub-seeds are small integers that can alias across
  streams. Every Stochastics stream is named and seeded from the master seed (`stochastics.random.derive_seed`).
- **Seasonality and pool records.** `flood_seasonality` applies the declustering and the maximum events per water
  year as RFA's manual describes them, and `pool_duration` removes days whose pool rises or falls faster than the
  threshold, each with the following high-pool days, before taking monthly percentiles. Both differ from RFA 1.1's
  code where that code departs from its manual.

## Not available in 0.1.0

- The Log Gumbel and Log GEV families (a Gumbel or GEV curve in the logarithm of flow) have no curve family of their
  own. Log Normal and Log Pearson Type III take their log base (`stochastics.frequency.ensemble.LOG_BASE_FAMILIES`).
- A `PointEstimate` recipe from a tabular curve is refused (code `point-estimate-curve`); see
  [the frequency recipe limits](../reference/frequency-recipe-limits.md).
