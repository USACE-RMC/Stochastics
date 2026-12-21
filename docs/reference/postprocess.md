# Frequency-curve post-processor

The formulation, its assumptions and the verification record are on the technical reference page [Frequency estimators](../technical-reference/estimators.md).

`stochastics.postprocess` turns weighted per-event responses from any model into annual frequency curves
with Monte Carlo errors and uncertainty products. It reads a recipe joined with the responses a model routed
from it ([event recipes and responses](recipe.md), joined on the positional `event_index`) and writes the
frequency-curve results contract 1.5 ([contracts Sections 12.4 to 12.6](../contracts.md#126-revision-15-the-storm-rate-interval-and-the-parametric-refit-band)).
The [guide](../guides/postprocess.md) walks through worked examples that run in the test suite
(`tests/postprocess/test_postprocess_guide.py::test_guide_blocks_run`), and the
[stochastic workflow guide](../guides/stochastic-workflow.md) runs the whole chain from a recipe to results.

## Algorithm

### Failure probability and consequence boundaries

`tests/postprocess/test_postprocess_events.py::test_algorithm_nine_failure_probability_within_one_percent`
checks annual probability of failure (APF): a capacity CDF is evaluated at each
annual maximum and averaged under the year weights. Its retained target is
0.0522145425679118 with a one-percent relative allowance. It does not evaluate a
consequence function, aggregate losses, or verify expected annual consequences.
The original failure-sampling report's consequence table/demo discrepancy remains
unresolved; no consequence-accumulator acceptance follows from this APF check.
The shared Numerics distributions also mean this test alone is not independent
verification of those distribution implementations.

### Fixed proposal boundary

The supported importance-sampling measures consume the weights of a declared
fixed proposal. Adaptive proposal updates, proposal-stage histories and mixture
denominator rules are outside this contract. They require a separately approved
design and scientific verification before admission; a successful fixed-proposal
run does not qualify adaptation.

1. **Join.** `EventTable.from_recipe` joins the recipe and the responses on `event_index` (contracts
   [Section 31.1](../contracts.md#311-the-join)) and gives every (event, target) cell a channel: routed, missing,
   skipped mass, skipped draw or none. `EventTable.from_arrays` builds the same table from plain arrays.
   The `weight` column describes event contributions. Annual and IID reads use `log_weight`, summed by year.
   Supply it for unequal contributions. For example, use `log_weight=np.log([0.2, 0.2, 2.6])` if these are
   likelihood ratios for three one-event years, or `log_weight=np.zeros(3)` if those years are nominal draws.
2. **Measure.** For tables without water-year cells, `measures.from_weight_scope` selects
   `StratifiedAnnual` for `fixed-quota-event` and `fixed-quota-annual`. Annual quotas integrate annual
   probabilities directly. The `iid-event` scope selects `PoissonEvents`. The `annual-maximum` and
   `nominal-year` scopes select `AnnualMaximum`. Choose `EnumeratedPairs` explicitly.
   A saved water-year layout requires `WaterYearCells` with the saved pseudo-year count and count law.
   Use `--measure auto` on the command line. Annual quotas and rainfall or volume frequency cells use the
   annual link. Event cells use the Poisson link at the saved rate. To evaluate a separate rate scenario,
   supply both `rate` and `allow_rate_override=True` and retain the reported `cell_rate`.
3. **Grids.** Without explicit nodes, 100 levels over each target's observed range (`grids.level_grid_driver`, or
   `grids.level_grid_scoped` under full uncertainty) and 100 AEPs from 0.99 to 1e-8 uniform in the
   standard-normal variate (`grids.aep_grid_driver`), or 1e-4 to 0.5 log-spaced (`grids.annual_grid_sst`) for a
   stratified or enumerated measure on a table with an annualizing rate.
4. **Assembly.** `assemble` reads each target per realization: a single pass reads its one realization; a
   `Predictive` table with event rates reads the `ku_group` mixture; a `FullUncertainty` table reads every
   realization and summarizes them.
5. **Uncertainty products** (optional, one per artifact): Beta limits at an input equivalent record length, the
   year-block bootstrap, the circular jackknife; the realization ensemble comes from step 4.
6. **Results.** `results.curves_table` and `results.metadata_for` build the 1.5 table and its metadata;
   `write_frequency_curves` writes Parquet and its CSV twin.

## Equations

Weights `w_e`, responses `v_e`, stratum `j(e)` with mass `M_j` (the routed and sampled-draw mass of the stratum)
and `K_j` contributing events. Under `renormalize_within_bin` a missing event's weight is shared within its
stratum, `w'_e = w_e M_j / (observed mass of j)`, and a stratum with no observed event, or whose surviving events
all weigh zero, adds its mass to `unaccounted_mass`; under `treat_as_non_exceeding` the missing mass joins `non_exceeding_mass`.

- **Stratified survival** (strict exceedance): `S(x) = Σ_e w'_e 1(v_e > x)`.
- **Monte Carlo error:** `Var S(x) = Σ_j M_j² p_j (1 − p_j) / (K_j − 1)`, `p_j` the stratum's share above `x`;
  strata with fewer than two contributing events are skipped.
- **Effective sample size** (Kish): `ESS = (Σ w)² / Σ w²` over the events exceeding the level.
- **Poisson annualization:** `AEP = 1 − exp(−λ min(S, 1))`, `SE_AEP = λ exp(−λ S) SE_S`; a level at an annual AEP
  reads the per-storm probability `s = −log(1 − AEP) / λ`.
- **Level inversion:** the distinct values in descending order against their cumulative exceedance positions
  (clamped to `1 − 1e-16`), read by RMC.Numerics `OrderedPairedData` with the standard-normal transform on
  probability (the logarithm on levels when `is_logarithmic`) and the ends held; no routed event, or a lone
  event without mass, reads NaN. The smallest value is an atom when it holds mass (the generalized inverse of the step function),
  whether one event or several tie there; a lone support point is an atom when it holds mass or two or more events tie at it, and then its value is
  returned at every AEP (also for log mode, without interpolation).
  Missing events and skipped mass do not create routed observations. Zero-weight routed
  observations retain the native event-count convention. Strict exceedance at the atom is zero.
- **Annual maxima:** plotting positions `F_i = (i − α) / (n + 1 − 2α)`, `α` 0 (Weibull), 0.5 (Hazen) or 0.44
  (Gringorten); importance-weighted years use `F_i = (c_i − α w_i) / (W + (1 − 2α) W / n)`, `c_i` the running
  weight. The unweighted order-statistic read at an AEP `a` takes the `(n − floor(a n))`-th smallest maximum in
  exact arithmetic, so `a = k / n` reads the `(n − k)`-th exactly.
  The raw order statistic always gives each year one vote. For maxima 1, 2, 10 and likelihoods 1, 1, 98,
  the self-normalized strict AEP at 5 is 0.98. At AEP 0.5 the raw order statistic is 2, the weighted
  Weibull plotting-position interpolation is about 8.10309 and the weighted generalized inverse is 10.
  The latter is the first observed level whose strict survival is at most 0.5. State which inverse you use.
- **Year maxima:** `M_y` is the largest value of the routed events of year `y`, negative values kept. A
  non-routed event (skipped mass, a skipped draw, a missing value under `"treat_as_non_exceeding"`) keeps its log
  weight in `W_y` but never raises `M_y`. A year without a routed event has `M_y = -inf`: under strict exceedance it
  exceeds no level (a year at 0 would read the same AEP at every level `x >= 0` and wrongly exceed every negative
  level). Its level read is `min(0, smallest routed year maximum)`, the documented 0 on non-negative responses.
  `AnnualMaximum.curve` and `PoissonEvents.curve` accept `-inf` year maxima; the importance-sampling estimators
  accept negative maxima and levels. `accumulate_years` (empty years at 0) and `ExactRainfallMeasure` keep
  non-negative depths.
- **Poisson events:** year weights `W_y = exp(Σ log w)`; the ordinary estimate `p = (1/N) Σ_y W_y 1(M_y > x)`
  and the self-normalized `p = Σ_y W_y 1(M_y > x) / Σ_y W_y`, with their standard errors
  `sd(W_y 1(M_y > x)) / √N` and `√(Σ W_y² (1(M_y > x) − p)²) / Σ W_y`. The self-normalized estimate (here and under
  `AnnualMaximum`) is read from `W_y / max W = exp(log W_y − max log W)`, so it holds at any log-weight scale
  (`stochastics.sampling.annual.self_normalized_exceedance`); the ordinary estimate refuses (`ValueError`) weights
  `exp(log W)` that overflow or all underflow.
- **Annual maximum replicates** multiply the baseline year likelihood by the multiplicities of its active
  events, then normalize across years for the empirical replicate distribution. This normalization also
  applies when the point curve reports ordinary importance sampling. A zero product removes the year.
  A replicate with no remaining mass reads the empty curve. A routed zero or negative maximum has support.
- **Poisson-events bootstrap marks:** a replicate with year multiplicities `m_y` weighs event `e` by
  `log w_e + log m_(y(e)) − log E_f[m]`, `E_f[m] = Σ_s f_s m_(y(s)) / Σ_s f_s` over every catalog storm `s` under the
  nominal mark law `f` (`CatalogYears.storm_weights`, uniform when absent; `CatalogYears.from_history` sets it to
  the catalog's `selection_probabilities` unless the catalog has uniform exposure and no selection weights), plus the count likelihood ratio per
  synthetic year, self-normalized over the years.
- **Enumerated pairs:** `AEP(x) = 1 − exp(−λ S(x))` exactly over the enumerated pairs; the level is
  `inf {x : AEP(x) ≤ p}`; no Monte Carlo error.
- **Predictive mixture:** `AEP(x) = Σ_g (W_g / W) (1 − exp(−λ_g S_g(x)))` over the `ku_group` groups, each
  group's weights renormalized to its total `W_g`. Missing and skipped mass diagnostics use the same group shares.
- **Beta limits (annual scale):** with `n` the ERL in years and `p = 1/T`, `(u_L, u_U)` are the
  `Beta((n + 1)(1 − p), (n + 1) p)` quantiles at `α` and `1 − α`, `α = (1 − level)/2`, of the annual
  non-exceedance probability (at a Weibull position the exact law of an order statistic of `n` annual maxima;
  Hutson, 1999). The limits are the curve's own annual read at `AEP_common = 1 − u_L` and `AEP_rare = 1 − u_U`, and
  the point is the same read at `p`, so it equals the curve's level at `1/T`. The read is the measure's: the exact
  atom measure through the count law for enumerated pairs, the survival kernel at the link's per-event
  probabilities (or at the AEPs under the identity link) for the stratified measure, the annual kernel or the
  plotting-position read for Poisson events and annual maxima, and the Normal-quantile interpolation of the
  water-year cells. No rate, hit fraction or count law enters the Beta law. `annual_beta_quantiles` is the one
  implementation; the SST runner's order-statistics band reads it.
- **Replicates under a count law:** an enumerated or stratified measure's replicate reads `1 - G_b(1 - S)` with the
  measure's count law at the replicate's mean (its shape held, so the band is conditional on it), and a Poisson-events
  replicate reweights each year by the count law's likelihood ratio `P_b(n_t) / P(n_t)`. When the catalog carries storm
  weights the replicate rate scales by the weights' mass of the drawn years.
- **Water-year cell replicates:** the block is the record water year (`EventTable.cell_water_years`, paired with the
  complete years by label). A replicate keeps each drawn cell's pseudo-years and events, and its AEP is
  `sum_c m_c a_c / sum_c m_c` with `a_c = 1 - exp(-lambda_b P_c)` (Poisson law) or `P_c` (annual law); each cell's
  within-stratum shares are fixed. Recipe design masses remain fixed. For arrays with no declared masses,
  the replicate recomputes stratum shares from drawn cells. Bootstrap and jackknife quantiles invert the
  annual jumps at routed values. Point curves and Beta limits retain Normal-quantile grid interpolation.
- **Bootstrap seed:** with a master seed `M`, the year draws are seeded by `derive_seed(M, "postprocess:bootstrap")`
  (the FNV-1a funnel of every named stream); an explicit `seed` is used as given.
- **Circular jackknife:** with `n` complete years and deletion count `d`, `se = √((n − d)/(d m) Σ_j (log x_(−j)
  − mean log x)²)` over the `m = n` circular deletions, limits `exp(log x ∓ z se)`, `z = Φ⁻¹((1 + level)/2)`.
- **Enforcement:** from the most common AEP to the rarest, the running maximum of each limit, then the minimum
  with the support ceiling.

## Parameters and units

Levels and responses are in the response's own unit (the `units` of the responses metadata); AEPs are annual
probabilities in (0, 1); weights are probability masses (per event, or per storm when the table carries an
annualizing rate `lambda_basin` in events per year); `erl_years` is in years. Defaults: `level_nodes` and
`aep_nodes` 100, `missing_event_policy="renormalize_within_bin"`, `positions="weibull"`, Beta `level=0.90`,
bootstrap `n_replicates=1000`, `level=0.90`, `rate_policy="record-count"`, jackknife `d=5`,
`level=0.95`. The bootstrap takes exactly one of `master_seed` (any integer; its low 32 bits enter the derivation
under the stream `postprocess:bootstrap`) and `seed` (a 32-bit integer used as given), and records `seed` in its
provenance and in the results metadata, with `master_seed` and `seed_stream` when the seed was derived.

## Assumptions and limits

- The weights are the sampling design's: the post-processor does not check that a design's weights describe the
  frequency of the inputs.
- `ess_annual` is computed by the water-year cell measure and by the stratified measure read without an
  annualizing rate (simulation effective years, not an equivalent record length).
- The equivalent record length is an input to the Beta limits, never estimated.

## Refusals

| Call | Refused (`ValueError`) |
|---|---|
| `assemble` | a `missing_event_policy` other than `"renormalize_within_bin"` or `"treat_as_non_exceeding"`, checked at entry whatever the measure (the stratified measure also checks its own at construction); a `PointEstimate` or `Predictive` table holding more than one realization (the message names `table`, its mode and its realization count): a single pass holds one realization, and a recipe of either mode declares one; a `Predictive` table whose events carry `ku_group` or their own rates read with `EnumeratedPairs` (the message names the measure): its pooled pairs read at one rate are not the mean of the groups' conditional annual curves, which only `StratifiedAnnual` reads (the annual-maximum and Poisson-events measures read synthetic years and use no rate); `realization_weights` that are not one finite, non-negative value per realization, or that put no positive weight on a realization with a level curve (two distinct support points or an all-tied atom) |

## Verification

The full-uncertainty `level-at-aep` value is the expected-probability level (the mean of levels is kept as
`mean_of_levels`); it is checked against RMC.Numerics `UncertaintyAnalysisResults`.

The estimators' agreement with plain Monte Carlo on problems with a known truth (every sampling design, both
normalizations, the effective sample sizes) is recorded on
[Importance sampling against plain Monte Carlo](sampling-verification.md).

| Component | Tests |
|---|---|
| Survival kernel | `tests/postprocess/test_postprocess_survival.py` (`test_tpt_benchmark_levels_and_masses`, `test_six_draw_bernoulli_variance_is_two_over_forty_five`, `test_worked_example_survival_support_atom_and_variance`, `test_prepare_refuses_each_violated_rule`) |
| Event table and join | `tests/postprocess/test_postprocess_table.py` (`test_status_matrix_maps_each_pair_to_its_channel`, `test_from_recipe_refuses_responses_of_another_recipe`, `test_from_arrays_refuses_each_violated_rule`) |
| Measures | `tests/postprocess/test_postprocess_measures.py` (`test_importance_sampled_annual_maximum_is_estimate_exceedance_bit_for_bit`, `test_annualize_and_its_standard_error_follow_the_poisson_link`, `test_kish_effective_sample_size_from_weights_and_log_weights`, `test_assemble_refuses_an_unknown_missing_event_policy`, `test_every_missing_event_policy_reads_the_annual_measures`, `test_assemble_refuses_a_single_pass_table_with_several_realizations`, `test_single_pass_tables_of_one_realization_and_full_uncertainty_ensembles_still_assemble`), `tests/postprocess/test_postprocess_events.py` (`test_poisson_events_is_estimate_exceedance_bit_for_bit`, `test_enumerated_pairs_match_the_exact_measure_and_the_count_mixture`) |
| Ensembles and the `Predictive` mixture | `tests/postprocess/test_postprocess_ensemble.py` (`test_expected_curve_is_uncertainty_analysis_results_on_the_survival_members`, `test_band_percentiles_agree_with_uncertainty_analysis_results`, `test_predictive_mixture_averages_conditional_annual_curves`, `test_annual_maximum_expected_curve_of_identical_realizations_is_the_realization_curve`), `tests/knowledge/test_knowledge_outer_loop.py::test_predictive_mixture_equals_the_full_uncertainty_mean_on_matched_draws` |
| Beta limits | `tests/postprocess/test_postprocess_beta.py` (`test_quantiles_are_the_order_statistic_law`, `test_every_measure_reads_its_limits_through_its_own_annual_read`, `test_the_limits_need_no_rate_and_no_hit_fraction`, `test_provenance_carries_the_record_length_only`, `test_a_limit_at_the_catalog_ceiling_is_a_finite_empirical_endpoint`) |
| Bootstrap and enforcement | `tests/postprocess/test_postprocess_bootstrap.py` (`test_draws_are_the_complete_year_bootstrap_stream`, `test_enforcement_is_a_running_maximum_capped_at_the_ceiling`) |
| Bootstrap seed | `tests/postprocess/test_postprocess_bootstrap.py` (`test_an_explicit_seed_keeps_the_pinned_draws_bands_and_provenance`, `test_a_master_seed_derives_the_seed_under_postprocess_bootstrap`, `test_the_seed_arguments_are_refused_together_absent_or_mistyped`, `test_the_bootstrap_stream_is_a_drawn_forcing_row_of_the_registry`, `test_the_results_metadata_records_the_seed_derivation`) |
| Jackknife | `tests/postprocess/test_postprocess_jackknife.py` (`test_jackknife_columns_and_refusals`) |
| Results 1.5 and the command line | `tests/postprocess/test_postprocess_results.py` (`test_two_writes_are_byte_identical_and_a_12_reader_reads_13`, `test_a_13_artifact_with_event_scale_beta_metadata_still_reads`, `test_a_12_artifact_reads_with_the_13_columns_filled`, `test_ess_annual_is_flagged_unavailable_on_every_row_without_it`, `test_command_line_assembles_a_recipe_and_its_responses`) |
| Stratified precision and diagnostics | `tests/postprocess/test_postprocess_stratified_precision.py` (`test_stratified_rows_carry_the_simulation_effective_years`, `test_ess_annual_leaves_every_other_column_unchanged`, `test_stratum_diagnostics_by_hand`, `test_the_diagnostics_product_of_a_stratified_run`, `test_a_mode2_recipe_reports_its_precision_and_bins`) |

## References

- Kish, L. (1965). *Survey Sampling*. Wiley (the effective sample size).
- Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley (the stratified estimator and its variance).
- Gringorten, I. I. (1963). A plotting rule for extreme probability paper. *Journal of Geophysical Research*,
  68(3), 813-814.
- Hazen, A. (1914). Storage to be provided in impounding reservoirs for municipal water supply. *Transactions of
  the American Society of Civil Engineers*, 77(1), 1539-1640. doi:10.1061/TACEAT.0002563.
- Weibull, W. (1939). *A Statistical Theory of the Strength of Materials*. Ingeniörsvetenskapsakademiens
  Handlingar 151, Stockholm (no DOI).
- Cunnane, C. (1978). Unbiased plotting positions: a review. *Journal of Hydrology*, 37(3-4), 205-222.
  doi:10.1016/0022-1694(78)90017-3.
- Hyndman, R. J., and Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*,
  50(4), 361-365 (the Type-7 percentiles).
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall (percentile
  intervals and the jackknife).
- Hutson, A. D. (1999). Calculating nonparametric confidence intervals for quantiles using fractional order
  statistics. *Journal of Applied Statistics*, 26(3), 343-353. doi:10.1080/02664769922458 (the annual-scale Beta
  law of an order statistic at a fractional position).

## The event table

::: stochastics.postprocess.table

## The survival kernel

::: stochastics.postprocess.survival

## Grids

::: stochastics.postprocess.grids

## Measures

::: stochastics.postprocess.measures

## Errors, effective sample sizes and flags

::: stochastics.postprocess.errors

## Assembly

::: stochastics.postprocess.assemble

## Cloud-compute runs

A cloud-compute run is one whole recipe, decided once by its planner and sliced for its event jobs
(`stochastics.recipe.slices`). The fan-in joins every job's responses with that recipe through
`EventTable.from_recipe`, so the weights are the planner's for every design, rule and mode; a job that failed or
returned nothing leaves its rows' responses missing, read under `missing_event_policy` with their planned weights.
A rows view of one slice is refused by the join (code `rows-view`). Verification: `tests/recipe/test_slices.py`
(`test_the_fan_in_of_the_jobs_is_the_whole_run`, `test_an_absent_job_is_missing_with_its_planned_weight`).

## Realization ensembles

An informal measurement on Windows, with no committed benchmark (one target, 100 level and 100 AEP nodes, 20
strata): a full-uncertainty assembly costs about 13 ms per realization at 1,000 and at 10,000 events per realization (1.26 s and 1.38 s for 100 realizations), so
10,000 realizations of 10,000 events take about 2.3 minutes per target; the summaries and the
`UncertaintyAnalysisResults` mean curve are a small part of it.

::: stochastics.postprocess.uncertainty.ensemble

## Year-block bootstrap

::: stochastics.postprocess.uncertainty.bootstrap

## Enforcement

::: stochastics.postprocess.uncertainty.enforce

## Beta intervals at an input equivalent record length

::: stochastics.postprocess.uncertainty.beta

## Circular jackknife

::: stochastics.postprocess.uncertainty.jackknife

## Results 1.5

`ess_annual` is written only on the `aep-at-level` rows of the water-year cell measure and of the stratified
measure read without an annualizing rate (`measures.simulation_effective_years`), as the simulation effective
years `P (1 - P) / SE^2` (Monte Carlo precision; not catalog information, not an equivalent record length). Every other row holds NaN, and every such row `curves_table` builds (the table `write_frequency_curves` writes) sets the flag bit
`FLAG_ESS_ANNUAL_UNAVAILABLE` (128) in `flags`, so a reader can tell "not computed" from a computed value. The bit belongs to the written table only:
the curves an assembly returns (`CurveResult.flags`) never carry it. A 1.2 artifact read through
`read_frequency_curves` has no 1.3 columns and its filled `flags` stay zero.

::: stochastics.postprocess.results

## Sampling diagnostics

::: stochastics.postprocess.diagnostics

## Command line

::: stochastics.cli.postprocess
