# RRFT (rainfall-frequency sampling, Mode 2)

RRFT samples rainfall events from a precipitation-frequency curve, scales a storm template to each event's depth at
the critical duration, routes the events through HEC-HMS and reports the response's frequency. Its sampling
specification defines three sampling types: single quantile, stratified and full uncertainty. In Stochastics each
is a rainfall-frequency recipe ([Mode 2](../guides/rainfall-recipes.md);
[technical reference](../technical-reference/rainfall-frequency.md)); the model routes the recipe's events and the
post-processor summarizes the responses.

## The three sampling types

| RRFT | Stochastics |
|---|---|
| Single-quantile sampling (Algorithm 1): R bootstrap refits at the ERL, one event at the fixed AEP per refit | `stochastics.recipe.single_quantile.generate_rainfall_single_quantile` (design `rainfall-single-quantile`) |
| The single-quantile result: histogram (Rice rule) and summary statistics of the sampled depths and of each response | `stochastics.postprocess.distribution.summarize_single_quantile` (`rice_bin_count`) |
| Stratified sampling (extreme-value stratification, AEP 0.99 to 1e-8) | `stochastics.recipe.rainfall.generate_rainfall_frequency` with `mode="PointEstimate"` and a `stochastics.sampling.stratify.MagnitudeStratification` on the Gumbel scale |
| Full-uncertainty sampling (Algorithm 2): a stratified run inside each bootstrap refit | `generate_rainfall_frequency` with `mode="FullUncertainty"` |
| Confidence bounds, median and expected curves over the refits | `stochastics.postprocess.uncertainty.ensemble.summarize_curves` and `expected_curve`, through `stochastics.postprocess.assemble.assemble` |
| The computed curve beside the expected curve | the paired `PointEstimate` run, written with the realization curves by `stochastics.postprocess.traces.write_realization_curves` |
| User-set confidence levels | `assemble(band_percentiles=)` |
| All realization traces | `stochastics.postprocess.traces` |

The realization bounds of RRFT's interface (100 to 10,000 for single quantile, 10 to 1,000 for full uncertainty) are
not statistical limits: outside them the generators warn (`stochastics.recipe.rainfall.RrftBoundsWarning`) and
generate as asked.

## The precipitation-frequency inputs

| RRFT | Stochastics |
|---|---|
| NOAA Atlas 14, area-averaged over the watershed | `stochastics.frequency.extraction.atlas14_curve`, or `stochastics frequency atlas14` |
| Bootstrap to the expected curve with RRFT's defaults (GEV, 1,000 realizations, ERL 150, seed 12345) | `atlas14_curve(method="Bootstrap", estimation_method=..., record_length=150, realizations=1000, seed=12345)`; see [the commands guide](../guides/study-and-frequency-commands.md) |
| A user-defined curve (AEP and depth pairs, or a distribution and its parameters) | `stochastics.frequency.supplied.build_supplied_frequency`, or `stochastics frequency supplied` |
| Coverage check of the AEP range, with an optional GEV extension | `stochastics.frequency.fit.validate_aep_range`, `fit_gev_to_quantiles` |
| Regional L-moment frequency from nearby daily gauges | `stochastics.frequency.ghcn_regional.regional_curve`, or `stochastics frequency regional` |
| Critical duration | `stochastics.frequency.duration.estimate_critical_duration` |
| Areal reduction | `stochastics.frequency.arf_table.ArealReductionFactor` |
| The five historic storm templates per watershed | `stochastics.transposition.storm_selection.select_historic_storms`; sub-basin hyetographs by `stochastics.gridded.basin_series.extract_basin_series` |
| Template scaled to the event depth at the critical duration | `stochastics.transposition.scaling.compute_scale_factor`; the apply kernel `stochastics.apply.write_rainfall_event` |
| HEC-HMS Specified Hyetograph meteorology and control window | `stochastics.exports.hms_met.write_specified_hyetograph_met`, `mode2_control_window` |

## Convention differences

- **Default estimation.** RRFT's literal defaults bootstrap the Atlas 14 curve at an ERL of 150. The package's
  default is the linked asymptotic-normal method at a solved record length
  (`stochastics.frequency.enums.FrequencyUncertaintyMethod`); pass `method="Bootstrap"`, `record_length=150` and
  `realizations=1000` (the package default is 10,000) to reproduce RRFT.
- **Antecedent conditions.** RRFT's sampling is AEP-neutral: fixed average antecedent conditions. A recipe may
  carry model-held slots for antecedent states, but none is needed to reproduce RRFT.
- **Random streams.** RRFT's random numbers are not reproduced; every Stochastics stream is named and seeded from the
  recipe's master seed.
