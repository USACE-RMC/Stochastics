# Credible range of storm transposition

Nonparametric stochastic storm transposition (SST) resamples a finite catalog: every synthetic event is a catalog
storm at a placement inside the transposition domain [1]–[3]. The synthetic record therefore cannot exceed the
largest depth the catalog and the geometry can produce, and its frequency curve flattens as it approaches that
depth. This page states the limits the analyzer reports for a bound catalog and geometry: the geometric hit
probability $`p_{hit}`$, the per-catalog ceiling of the minimum resolvable annual exceedance probability (AEP) and its
$`\mathrm{Beta}(1, n)`$ sampling law, the geometry ceiling $`C_{geom}`$, the overlap diagnostic $`\alpha(z)`$, the flat-tail
onset, the sampling-requirement ladder and the predicted probability of improving on an observed basin-average
record. The code is `stochastics.transposition.analyzer`: the ceiling predictors (`aep_min_point`,
`aep_min_from_count`, `beta_ceiling_quantile`, ...), `StormTranspositionAnalyzer.compute_diagnostics` and
`CredibleRangeDiagnostics`, `measure_flat_tail_onset`, and `improvement_exceedance_fractions` with
`predicted_improvement_aep`. The [analyzer guide](../guides/analyzer.md) walks through a run and lists every
diagnostics field; the [API reference](../reference/analyzer.md) documents the functions.

## 1 Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`Y`$ | Catalog record length, years |
| $`n`$ | Catalog storm count; $`m = \lambda Y`$ its expectation under Poisson arrivals |
| $`\lambda`$ | Catalog arrival rate, storms per year (counted $`n/Y`$, calibrated or declared) |
| $`Y_j`$, $`a_j = 1/Y_j`$ | Exposure window of storm $`j`$ and its exposure rate |
| $`s_j`$ | Selection weight of storm $`j`$ (1 unless the catalog is selection-weighted) |
| $`q_j = a_j s_j / \sum_k a_k s_k`$ | Probability that a synthetic event draws storm $`j`$ |
| $`\lambda_b`$ | The analyzer's annualizing rate, $`\lambda_b = p \cdot \lambda_{op}`$: the thinning probability $`p`$ (1 for spatial catalogs) times the operative rate (the exposure sum $`\sum_j a_j`$ of a record-count catalog, the declared rate otherwise) |
| $`A_B`$, $`A_D`$ | Rasterized watershed and transposition-domain areas |
| $`p_{hit} = A_B / A_D`$ | Geometric basin hit probability |
| $`V_j`$ | Composed valid-placement set of storm $`j`$ (placements keeping the watershed inside the domain and the storm's footprint) |
| $`D_j(v)`$ | Basin-average depth of storm $`j`$ at placement $`v`$ |
| $`S`$ | Survival function of the per-storm parent law of the depth in question |
| $`D_{max}`$ | Largest catalog depth (point or basin average, as stated) |
| $`z`$ | A depth level |

### Geometric hit probability and the point caps

In the top-hat point world (every storm uniform in depth over its footprint, centers uniform over the domain), a
storm lands on a basin with probability $`p_{hit} = A_B / A_D`$, so storms reach the basin at rate $`\lambda p_{hit}`$.
Resampling cannot produce a depth above $`D_{max}`$, whose per-storm parent exceedance probability is $`S(D_{max})`$.
Linearizing $`1 - e^{-x} \approx x`$, the minimum resolvable AEP of one catalog is $`\lambda p_{hit} S(D_{max})`$, and
with $`S(D_{max}) \approx 1/(n+1) \approx 1/(\lambda Y)`$ the distribution-free point floor and its return-period cap
are

```math
\mathrm{AEP}_{min} = \frac{p_{hit}}{Y}, \qquad T_{cap} = \frac{Y}{p_{hit}}, \qquad (1)
```

(`aep_min_point`, `return_period_cap`). The count form keeps the storm count,

```math
\mathrm{AEP}_{min} = \frac{\lambda\, p_{hit}}{n + 1}, \qquad (2)
```

(`aep_min_from_count`). With exposure-weighted selection the maximum storm $`j^\ast`$ is drawn with probability
$`q_{j^\ast}`$, which replaces $`1/n`$:

```math
T_{w} = \frac{\sum_j a_j s_j}{\lambda\, p_{hit}\, a_{j^\ast} s_{j^\ast}}, \qquad
T_{win} = \frac{Y_{j^\ast} / s_{j^\ast}}{p_{hit}}, \qquad (3)
```

the weighted cap and the exposure-window cap (`weighted_return_period_cap`, `exposure_window_return_period_cap`).
Both reduce to (1) when every storm has exposure $`Y`$ and weight 1; $`T_w = T_{win}`$ when $`\lambda = \sum_j a_j s_j`$.
A storm with a longer exposure window, such as a historical maximum with $`Y_{j^\ast} \gt Y`$, extends the cap by the
ratio of windows [4].

### The Beta(1, n) ceiling law

For $`n`$ independent storms from a continuous parent, $`U = S(D_{max})`$ is the survival of the sample maximum, so
$`U \sim \mathrm{Beta}(1, n)`$ [5]:

```math
P(U \le u) = 1 - (1 - u)^n, \qquad \mathrm{E}[U \mid n] = \frac{1}{n+1}. \qquad (4)
```

The linearized minimum resolvable AEP of a catalog is $`\lambda_b U`$, a random quantity across catalogs of the same
climate. Its mean, median and quantiles are

```math
\mathrm{E}[\lambda_b U] = \frac{\lambda_b}{n+1}, \qquad
Q_q(\lambda_b U) = \lambda_b \left[1 - (1-q)^{1/n}\right], \qquad (5)
```

(`beta_ceiling_mean`, `beta_ceiling_median`, `beta_ceiling_quantile`). Its coefficient of variation is
$`\sqrt{n/(n+2)}`$, close to 1, so a single catalog's ceiling can sit an order of magnitude from its mean; the
diagnostics report the 5 and 95 percent quantiles. When the count itself is Poisson, $`N \sim \mathrm{Poisson}(m)`$,
and an empty catalog contributes $`U = 1`$,

```math
\mathrm{E}[U] = \sum_{k \ge 0} \frac{e^{-m} m^k}{k!}\,\frac{1}{k+1} = \frac{1 - e^{-m}}{m}, \qquad (6)
```

(`expected_survival_at_max_poisson`), so the expected linearized point floor is exactly

```math
\mathrm{E}[\lambda\, p_{hit}\, U] = \frac{p_{hit}}{Y}\left(1 - e^{-\lambda Y}\right), \qquad (7)
```

(`expected_linearized_aep_min`), which tends to (1) as $`\lambda Y`$ grows.

### The geometry ceiling

A basin-average read is bounded by the largest basin-average depth any storm reaches at any of its valid
placements,

```math
C_{geom} = \max_j \max_{v \in V_j} D_j(v), \qquad (8)
```

computed exactly by enumerating every placement of every storm (`StormTranspositionAnalyzer.prepare_sweep`,
reported as `c_geom_empirical` with the storm and placement attaining it). No synthetic event of either read can
exceed it; it is a property of the finite archive and the geometry, not a physical upper bound on rainfall.

### The overlap diagnostic

A storm whose point depth exceeds $`z`$ reaches a basin-average depth $`z`$ only at favorable placements. With
$`\Phi_j \subseteq V_j`$ the placements that put storm $`j`$'s peak cell inside the watershed, $`d_j`$ its point depth and
$`J(z) = \{j : d_j \gt z,\ \Phi_j \ne \emptyset\}`$,

```math
\hat\alpha(z) = \frac{1}{|J(z)|} \sum_{j \in J(z)} \frac{|\{v \in \Phi_j : D_j(v) \ge z\}|}{|\Phi_j|}, \qquad (9)
```

on an evenly spaced grid of levels from the median storm point depth to the largest (`alpha_levels`,
`alpha_values`, `alpha_qualifying_storm_counts`; NaN where $`J(z)`$ is empty). $`\hat\alpha \ll 1`$ means the
basin-average curve is resolved by increasingly favorable placements of a few top storms rather than by independent
storm evidence; the basin-average cap then exceeds the point cap by about the factor $`1/\alpha(D_{max})`$.

### The flat-tail onset

With an assembled curve $`x_i`$ at ascending AEP nodes $`e_i`$ and $`\zeta_i = \Phi^{-1}(1 - e_i)`$, the local slope in
standard-normal score by log depth is

```math
\sigma_i = \frac{\ln x_i - \ln x_{i+1}}{\zeta_i - \zeta_{i+1}}. \qquad (10)
```

Scanning from the rarest node, the onset is the largest $`e_{i+1}`$ such that $`\sigma_k`$ stays below the tolerance
for every $`k \le i`$ (`measure_flat_tail_onset`; NaN when the rarest slope already exceeds it or a non-positive depth
ends the scan). It is measured on the annual-maximum read of a run and marks where the curve has stopped resolving.

### The sampling-requirement ladder

The caps are expected waiting times of the resampler, not return periods in nature. Each is the inverse rate of a
coincidence the synthetic record must realize. The rungs are stated for uniform storm selection, with
$`\lambda_b = n/Y`$:

| Rung | Coincidence | Waiting time, years |
|---|---|---|
| 1 | any storm is drawn | $`Y/n`$ |
| 2 | the maximum storm is drawn, anywhere | $`Y`$ |
| 3 | the maximum point observation lands on the basin | $`T_{cap} = Y/p_{hit}`$ |
| 4 | the storm attaining $`C_{geom}`$ is drawn at its best placement | $`Y \lvert V_{c} \rvert`$ |

with $`c`$ the storm attaining $`C_{geom}`$ (`c_geom_storm_index`) and $`|V_c|`$ its valid-placement count
(`per_storm_valid_placement_counts`). Rung 3 is where a deep curve begins to bend; rung 4, the placement-exhaustion
scale, is where it flattens completely, and the flat-tail onset (10) measures it on a run. Between the two the
curve remains increasing, but its resolution comes from placement diversity alone. The rungs count coincidences and
contain no depths.

### The improvement predictor

Whether SST resolves anything beyond an observed basin-average record $`x_{obs}`$ depends on how often a fresh
placement of a catalog storm exceeds it. With

```math
\zeta_j = \frac{|\{v \in V_j : D_j(v) > x_{obs}\}|}{|V_j|}, \qquad (11)
```

the probability that a uniform placement of storm $`j`$ exceeds the record (`improvement_exceedance_fractions`, by
exact enumeration), each synthetic event exceeds the record with probability $`\sum_j q_j \zeta_j`$. Thinning the
Poisson arrivals [6], the exceeding events arrive at rate $`\lambda \sum_j q_j \zeta_j`$, and

```math
\mathrm{AEP}_{improve} = 1 - \exp\!\Big(-\lambda \sum_j q_j\, \zeta_j\Big), \qquad (12)
```

(`predicted_improvement_aep`; $`q_j = 1/n`$ by default, so $`\mathrm{AEP}_{improve} = 1 - e^{-(\lambda/n)\sum_j \zeta_j}`$).
The rate is the rate of the events the fractions condition on: because every $`V_j`$ includes placements that miss
the basin, it is the domain-scale rate ($`\lambda_b`$ of a spatial catalog), with no further factor $`p_{hit}`$.

## 2 Numerical implementation

- The ceiling predictors are closed forms evaluated in double precision. The Beta quantile (5) is evaluated as
  $`\lambda_b \cdot -(\exp(\ln(1 - q)/n) - 1)`$; the improvement predictor (12) uses `expm1`, so a small product keeps its precision.
- $`p_{hit}`$ is the ratio of the rasterized mask areas (`CellWeightMask.total_area`), not of the polygons.
- The sweep behind (8) and (9) enumerates every composed valid placement of every storm through
  `ResponseKernels.enumerate_basin_average_depths` (each depth bit-identical to the scalar kernel), keeps each
  storm's best depth and placement (the first attaining the maximum; NaN depths never win), takes the storm's point
  depth as the first cell attaining its largest storm total, and sorts each storm's favorable depths once so every
  level of (9) is a binary search. The sweep is cached on the analyzer and in the prepared-kernels bundle.
- The maximum storm of (3) is the storm with the largest source basin-average depth (the first on ties). For a
  selection-weighted catalog the Beta quantities (4)–(5) are reported as NaN, because the storms are no longer
  equally likely.
- Under a non-Poisson arrival model (`arrival_model`) the diagnostics add the model's exact forms
  (`aep_min_from_count_exact`, `beta_ceiling_*_exact`) beside the linearized Poisson ones.
- The flat-tail onset is computed on the AEP grid of the run with the standard-normal quantile of
  `pynumerics.distributions.standard_z`; a run-free `compute_diagnostics` reports it as NaN.
- The improvement fractions (11) use strict exceedance, refuse unprepared kernels and storms without valid
  placements (the analyzer cannot sample them), and accept an intensity multiplier.

## 3 Parameters

| Symbol | Argument | Meaning | Valid range | US customary | SI |
|---|---|---|---|---|---|
| $`\lambda`$, $`\lambda_b`$ | `arrival_rate`, `basin_rate` | Arrival or annualizing rate | positive, finite | per year | per year |
| $`p_{hit}`$ | `basin_hit_probability` | Basin-to-domain area ratio | $`(0, 1]`$ | — | — |
| $`Y`$ | `record_years` | Record length | positive, finite | years | years |
| $`n`$ | `storm_count` | Storm count | $`\ge 1`$ | — | — |
| $`m`$ | `expected_storm_count` | Expected storm count $`\lambda Y`$ | positive, finite | — | — |
| $`q`$ | `probability` | Beta quantile level | $`[0, 1]`$ | — | — |
| $`\sum_j a_j s_j`$ | `exposure_sum` | Selection-rate aggregate | positive, finite | per year | per year |
| $`a_{j^\ast} s_{j^\ast}`$ | `max_storm_exposure_rate` | Maximum storm's selection rate | positive, finite | per year | per year |
| $`Y_{j^\ast}`$ | `max_storm_exposure_years` | Maximum storm's exposure window | positive, finite | years | years |
| $`\zeta_j`$ | `exceedance_probabilities` | Per-storm exceedance fractions | $`[0, 1]`$, nonempty | — | — |
| $`q_j`$ (unnormalized) | `storm_weights` | Storm selection weights | finite, $`\ge 0`$, positive sum | — | — |
| $`x_{obs}`$, $`z`$ | `threshold`, `alpha_levels` | Basin-average depth | not NaN | in | mm |
| $`C_{geom}`$ | `c_geom_empirical` | Geometry ceiling | — | in | mm |
| $`A_B`$, $`A_D`$ | `basin_area`, `domain_area` | Rasterized areas | positive | squared CRS units | squared CRS units |
| — | `flat_tail_slope_tolerance` | Slope tolerance of (10) | positive | — | — |

Depths are in the catalog's depth unit; the analyzer converts nothing.

## 4 Assumptions and limitations

- The point caps (1)–(3) and the Beta law (4)–(7) assume independent, identically distributed storms with a
  continuous parent and uniform storm occurrence over a homogeneous transposition domain. Orographic gradients,
  storm-track anisotropy and climatological heterogeneity violate it; normalization of storms changes the depths
  attached to the caps but not the coincidence counts of the ladder.
- The ceiling law describes catalog-to-catalog spread of the resampler's limit. It is not a confidence interval
  for any quantile of the parent and says nothing about the true return period of $`C_{geom}`$, which is not
  estimable nonparametrically.
- The overlap diagnostic (9) is an empirical average over catalog storms at the catalog's own levels; above the
  largest point depth no storm qualifies and it is NaN. Closing the basin-average cap at $`z = D_{max}`$ requires
  parent draws beyond the catalog, which the analyzer does not make.
- The improvement predictor (12) is exact for Poisson arrivals given exact fractions; under an overdispersed or
  coupled arrival law it is the Poisson approximation. It predicts exceedance of a fixed threshold, not the
  sampling distribution of the observed record itself.
- The flat-tail onset depends on the grid, the tolerance and the run's sampling noise; it is a measurement, not a
  closed form.
- The caps are sampling requirements of the resampler. A depth read beyond $`T_{cap}`$ is resolved by placement
  diversity and must not be quoted as a return-period estimate.

## 5 Validation

| Evidence | Kind | Where |
|---|---|---|
| Point and count floors (1)–(2) and $`\mathrm{E}[U \mid n]`$ against their closed forms | regression | `tests/transposition/test_analyzer.py::test_point_and_count_floors_match_closed_forms` |
| The Beta mean, median and quantiles (5) against `scipy.stats.beta(1, n)` within $`10^{-12}`$ for $`n \in \{5, 40, 400\}`$ | numerical verification | `test_beta_ceiling_law_matches_scipy_beta` |
| The Poisson-marginalized mean (6) against direct summation of the Poisson mixture within $`10^{-12}`$, and (7) | numerical verification | `test_poisson_marginalized_mean_matches_direct_summation` |
| The weighted and exposure-window caps (3) reduce exactly to (1) under uniform exposure and extend by the window ratio for a historical maximum | regression | `test_weighted_cap_uniform_reduction_is_exact`, `test_weighted_cap_historical_maximum_extends_by_exposure_ratio` |
| $`p_{hit}`$, the caps, $`C_{geom}`$ (8) and every storm's best placement against an independent placement-by-placement enumeration; $`\hat\alpha \in [0, 1]`$ and NaN above the largest point depth | numerical verification | `test_diagnostics_match_independent_enumeration` |
| No per-storm or annual-maximum depth exceeds $`C_{geom}`$ | regression | `test_hard_cap_at_empirical_ceiling_is_exact` |
| The flat-tail onset rules of (10) | regression | `test_flat_tail_onset_rules` |
| The improvement predictor (12) against the reference values of the paper's analysis code (`sstcap.geometry.predicted_improvement_aep`) within $`10^{-14}`$, its limits, monotonicity, weight reduction and refusals | regression | `test_improvement_predictor_*` in `tests/transposition/test_analyzer.py` |
| The fractions (11) against a placement-by-placement enumeration, and (12) against a 200,000-year Poisson synthetic-year simulation within 5 standard errors | numerical verification | `test_improvement_fractions_match_direct_enumeration`, `test_improvement_prediction_matches_simulated_record_improvements` |

The statistical evidence for the theory itself (the point floor recovered across replicate worlds, the $`\mathrm{Beta}(1, n)`$
spread of simulated ceilings, the basin-average ceiling and the improvement predictor against simulated
improvement rates in a disk-geometry world) comes from the synthetic laboratory of the authors' credible-range
study, which is not yet published. The package carries no separate laboratory: it was retired because the study's
laboratory covers it. Scientific validation at real basins is unqualified.

## 6 References

1. E. Foufoula-Georgiou, "A probabilistic storm transposition approach for estimating exceedance probabilities of
   extreme precipitation depths," *Water Resour. Res.*, vol. 25, no. 5, pp. 799–815, 1989, doi:
   [10.1029/WR025i005p00799](https://doi.org/10.1029/WR025i005p00799).
2. D. B. Wright, J. A. Smith, G. Villarini, and M. L. Baeck, "Estimating the frequency of extreme rainfall using
   weather radar and stochastic storm transposition," *J. Hydrol.*, vol. 488, pp. 150–165, 2013, doi:
   [10.1016/j.jhydrol.2013.03.003](https://doi.org/10.1016/j.jhydrol.2013.03.003).
3. D. B. Wright, G. Yu, and J. F. England, "Six decades of rainfall and flood frequency analysis using stochastic
   storm transposition: Review, progress, and prospects," *J. Hydrol.*, vol. 585, Art. no. 124816, 2020, doi:
   [10.1016/j.jhydrol.2020.124816](https://doi.org/10.1016/j.jhydrol.2020.124816).
4. R. M. Hirsch and J. R. Stedinger, "Plotting positions for historical floods and their precision," *Water
   Resour. Res.*, vol. 23, no. 4, pp. 715–727, 1987, doi:
   [10.1029/WR023i004p00715](https://doi.org/10.1029/WR023i004p00715).
5. H. A. David and H. N. Nagaraja, *Order Statistics*, 3rd ed. Hoboken, NJ, USA: Wiley, 2003, doi:
   [10.1002/0471722162](https://doi.org/10.1002/0471722162).
6. J. F. C. Kingman, *Poisson Processes* (Oxford Studies in Probability 3). Oxford, U.K.: Clarendon Press, 1993,
   doi: [10.1093/oso/9780198536932.001.0001](https://doi.org/10.1093/oso/9780198536932.001.0001).
