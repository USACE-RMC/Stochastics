# Rainfall-frequency recipes (Mode 2)

`stochastics.recipe.rainfall.generate_rainfall_frequency` decides every event of a parametric
rainfall-frequency run before any routing: a stratified basin-average depth from a precipitation-frequency
curve, an areal reduction factor, a month, a storm pattern eligible in that month, and the factor that scales
the pattern to the depth. `stochastics.apply.write_rainfall_event` applies one decision to holder-prepared
pattern grids. The decisions are those of the reference `RainfallFrequencySimulation` driver, in all three of
its modes. The [user guide](../guides/rainfall-recipes.md) runs an example; the recipe contract is
[Event recipes and routed responses](../reference/recipe.md).

## Mathematical formulation

A run has $`K`$ magnitude bins with $`M`$ events each, $`E = KM`$ events per realization, and $`R`$ realizations
($`R = 1`$ except in `FullUncertainty`).

**Magnitude.** In bin $`j`$, the event's non-exceedance probability $`p_e`$ and weight $`w_e`$ come from the
[magnitude stratification](magnitude-stratification.md) under the configured within-bin rule. Its depth is the
quantile of the frequency curve of the event's knowledge draw $`r`$:

```math
x_e = F_r^{-1}(p_e). \qquad (1)
```

$`F_r`$ is the certain curve (`PointEstimate`), an exact stored point mean or co-monotonic median table, a row of
an estimated or imported parameter ensemble, or one percentile realization of a tabular uncertain curve.

**Areal reduction.** A point-depth curve is reduced to a basin average at the critical duration:

```math
T_e = x_e \, A_r(D_c), \qquad (2)
```

where $`A_r(D_c)`$ is a fixed factor, the factor curve read at $`D_c`$ by linear interpolation in duration, or, with
an uncertain factor curve, the realization's co-monotonic percentile curve read at $`D_c`$. A basin-average curve
takes $`A \equiv 1`$ and refuses a factor. The published NUREG/CR-7271 factors
(`stochastics.frequency.arf_table.estimate_areal_reduction`) interpolate linearly in $`\ln(\text{area})`$ between
the 10 mi² anchor (factor 1) and the 400, 2,000 and 10,000 mi² nodes, hold the 10,000 mi² value beyond, and
repeat the 1-day factor at 6, 12 and 24 hours, the 2-day factor at 48 hours and the 3-day factor at 72 and
96 hours.

**Month.** With the twelve seasonality weights $`s_1, \dots, s_{12}`$ normalized in declared order,
$`F_i = \sum_{k \le i} s_k / \sum_k s_k`$ and $`F_{12} = 1`$, the event's month is

```math
m_e = \min\{\, i : u_e < F_i \,\}, \qquad (3)
```

with $`u_e`$ from the `Seasonality` stream. Under seasonality knowledge uncertainty the PMF is the realization's:
a Wilson-score box draws $`s_i = L_i + u_i (U_i - L_i)`$ month by month from the Wilson interval
$`[L_i, U_i]`$ of the observed month counts and renormalizes; the Dirichlet option draws
$`(s_1, \dots, s_{12}) \sim \mathop{\mathrm{Dirichlet}}(\alpha)`$ through RMC.Numerics.

**Pattern.** The month's pool is the patterns eligible in $`m_e`$ with positive weight, in pattern order, with
cumulative normalized weights $`c_1 \le \dots \le c_n = 1`$. The pattern is

```math
k_e = \text{pool}\big[\min\{\, i : v_e < c_i \,\}\big], \qquad (4)
```

with $`v_e`$ from the `Patterns` stream. The season is drawn first and the pattern within it ("season-first").

**Scale factor.** Each prepared pattern $`k`$ holds depths $`P_{k,i,t}`$ for unit $`i`$ (sub-basin, area fraction
$`a_i`$, $`\sum_i a_i = 1`$) and step $`t`$ of the window. Its basin-average critical-duration peak is

```math
P_k^\ast = \max_{\tau} \sum_{t=\tau}^{\tau + K_c - 1} \sum_i a_i P_{k,i,t}, \qquad
\tau_k = \text{the earliest maximizing } \tau, \qquad (5)
```

and the common factor is one IEEE division,

```math
\lambda_e = T_e / P_{k_e}^\ast. \qquad (6)
```

**Scaled hyetographs.** The routed depth of unit $`i`$ at step $`t`$ is

```math
y_{i,t} = \begin{cases}
\lambda_e P_{k,i,t} & \texttt{entire\_pattern}, \text{ or } \tau_k \le t < \tau_k + K_c
\\ P_{k,i,t} & \texttt{peak\_duration\_window}, \text{ otherwise.}
\end{cases} \qquad (7)
```

Both modes give the peak window a basin-average depth of exactly $`T_e`$ (up to rounding of the products).
`entire_pattern` scales every ordinate, so the scaled pattern's global $`D_c`$ peak is $`T_e`$ and its total depth
is $`\lambda_e`$ times the pattern's. `peak_duration_window` leaves the ordinates outside the window unchanged;
when $`\lambda_e \lt 1`$ another window of the scaled pattern can hold more than $`T_e`$, and the event's total depth
is not a fixed multiple of the pattern's.

**Calendar.** The event starts at the anchor date of its month, `(anchor_year, m_e, anchor_day_of_month)`
(2001 and 15 by default), so monthly model parameters and the evapotranspiration of the month apply.

**Skips.** An event with $`1 - p_e`$ above `skip_event_aep` is marked skipped (`status = 1`): it keeps its weight
as non-exceeding mass and is not routed. The draws of later events do not shift.

## Numerical implementation

- **Streams.** `Magnitude`, `Seasonality` and `Patterns`, one uniform per event each, in event order. In
  `PointEstimate` and `Predictive` (layout `stochastics-single-pass-v1`) each stream is one table of $`E`$ uniforms from
  `MersenneTwister(derive_seed(master_seed, name))`, bin-major for the magnitude. In `FullUncertainty`
  (layout `stochastics-full-uncertainty-v1`) realization $`r`$ draws from `MersenneTwister(seed_vector[r])`, the stream's
  seed vector of $`R`$ seeds drawn by `Next(1, int.MaxValue)`. Every event draws, skipped or not.
- **Knowledge draws.** `FullUncertainty` makes one knowledge draw per realization and `Predictive` one per
  event (`ku_group` is the event index), through `stochastics.knowledge.draw_knowledge`: the curve row
  (stream `FrequencyCurve.Uncertainty`, a cumulative-weight walk unless the counts match), the epistemic
  percentiles of the areal-reduction curve, a tabular curve and the model's percentile slots (a Latin
  hypercube over the run by default, stream `Epistemic`), the seasonality PMF (`Seasonality.Uncertainty`) and
  the model's row slots.
- **Quantiles.** $`F^{-1}`$ is the RMC.Numerics inverse CDF of the curve, evaluated once over each draw's
  probabilities. A table that does not cover a sampled probability is refused; no tail is invented.
- **Sums.** The season and pool normalizations and the area-weighted basin average are sequential sums in
  declared order, from a zero accumulator; the last cumulative weight is set to exactly 1.
- **Cloud compute.** A cloud-compute run is this recipe, decided once at one master seed and cut into slices for its
  event jobs (contracts Section 30.10), so every draw, weight and curve is the whole run's.

## Parameters

| Symbol or argument | Meaning | Range | Units (US / SI) |
|---|---|---|---|
| `curve` ($`F`$) | precipitation-frequency curve at duration $`D_c`$ | quantity `PrecipitationDepth`, matching units and duration | in / mm |
| `magnitude` | [magnitude stratification](magnitude-stratification.md) | AEP range in (0, 1), $`K \ge 2`$ | dimensionless |
| `events_per_bin` ($`M`$) | events per bin | positive integer; $`KMR`$ fits int32 | count |
| `areal_reduction` ($`A`$) | fixed factor or duration curve | finite positive at $`D_c`$; point-depth curves only | dimensionless |
| `seasonality` ($`s_i`$) | twelve month weights | finite, non-negative, positive total | dimensionless |
| `grid.time_step_hours` ($`\Delta t`$) | model step | positive | h |
| `grid.critical_duration_hours` ($`D_c`$) | critical duration | whole number of steps within the window | h |
| `patterns` | prepared pattern summaries ($`P_k^\ast`$, $`\tau_k`$, weights, eligible months) | positive peaks | in / mm |
| `scaling_mode` | `entire_pattern` or `peak_duration_window` | | |
| `mode` | `PointEstimate`, `Predictive`, `FullUncertainty` | | |
| `realizations` ($`R`$) | knowledge realizations (`FullUncertainty`) | positive integer | count |

## Assumptions and limitations

- The frequency curve is a basin-average depth curve at the critical duration, or a point curve with an areal
  reduction factor that converts it. The method assumes the critical duration's depth is the magnitude that
  governs the response; the pattern carries everything else (timing, spatial distribution, antecedent rain in
  the window).
- Patterns are prepared on the model grid by the data holder (`stochastics.pattern_preparation`) and summarized
  by its rules; the generator never resamples a pattern.
- The magnitude and the pattern are independent given the month.
- Antecedent offset is zero; pool rain on reservoirs, secondary sources and date-index chains are not generated
  by this function.
- In the knowledge modes a tabular uncertain curve is generated; route such recipes through a holder that
  supports them.
- Every limit of the [magnitude stratification](magnitude-stratification.md) applies, including the quadrature
  error of the `uniform_in_variate` and `midpoint` rules.

## Verification

| Evidence | Kind | Where |
|---|---|---|
| Recipe rules, refusals and the Parquet round trip | regression | `tests/recipe/test_rainfall_generator.py`, `tests/recipe/test_rainfall_knowledge_generator.py` |
| The four within-bin rules against plain Monte Carlo on a Gumbel magnitude with a known truth, at the screening stratification | numerical verification | [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) (`tests/sampling/test_stratify_against_plain_monte_carlo.py`) |

There is no Stochastics test that recovers a known flood-frequency curve from routed Mode 2 recipes, and **scientific validation on observed data is unqualified**.

## References

- Nathan, R., and Weinmann, E. (2013). *Australian Rainfall and Runoff Discussion Paper: Monte Carlo Simulation
  Techniques*. Engineers Australia.
- Smith, C. H. (2018). A robust and efficient stochastic simulation framework for estimating reservoir
  stage-frequency curves with uncertainty bounds. ANCOLD.
- Kao, S.-C., and DeNeale, S. T. (2021). *Application of Point Precipitation Frequency Estimates to
  Watersheds*. NUREG/CR-7271 (ORNL/SPR-2019/1323). U.S. Nuclear Regulatory Commission (the M5 areal reduction
  factors).
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the
  American Statistical Association*, 22(158), 209-212.
