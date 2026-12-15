# Basin-average parent of pooled pairs

`stochastics.transposition.basin_parent` fits a storm-transposition parent to the basin-average depth the basin
receives: every (storm, placement) pair $`D(s, x)`$ of a `TranspositionDepthTable`, each weighted by its nominal pair
probability $`p(s, x)`$ (exposure-weighted storm times uniform placement). Storm marks are never fitted. Above a
threshold $`u`$ the pairs follow a generalized Pareto law at the pooled counted rate

```math
\lambda = \Lambda_D(u) = R \sum_{D(s, x) > u} p(s, x), \qquad (1)
```

where $`R`$ is the catalog's operative storm rate.

## Threshold

`threshold="score-test"` chooses $`u`$ among `candidates` by the [blocked score test](threshold-selection.md), the pairs
weighted by $`p`$ and blocked by the water year of their storm (`start_month=10`; `block_years` names the complete years,
empty ones included). A number states $`u`$.

## Pooled and seasonal

- `season="pooled"`: one weighted GPD of the pairs above $`u`$. Its annual maximum is the GEV of the Poisson-GPD map at
  $`\lambda`$. `definition()` returns `RainfallParentDefinition.pot_gpd(u, scale, shape, λ, hours, units)`, whose
  reference rate must equal the catalog's operative rate, so bind it to `rated_catalog(catalog)`, the catalog at
  $`\lambda`$.
- `season="seasonal"`: the Coles seasonal point process of RMC-BestFit's `PointProcessModel`. The water year splits at
  the valley months of the monthly counts of the storms reaching above $`u`$ (`season_change_points`, BestFit's
  histogram rule; a flat histogram or no two separated peaks is refused), or at stated block days
  `change_points=(K1, K2)`, $`1 \le K_1 \lt K_2 \le 367`$ (recorded as `change_point_rule` `stated`). Season $`j`$ holds a GEV whose intensity above
  $`u`$ is $`\Lambda_j(x) = [1 + \xi_j (x - \mu_j)/\sigma_j]^{-1/\xi_j}`$ per year of its exposure share $`p_j`$ of the 366
  block days. The annual maximum is the product of the seasons' annual GEVs, a `CompetingRisks` maximum
  (`annual_distribution()`). `definition()` returns `RainfallParentDefinition.annual_distribution` of that maximum;
  at the summed seasonal rate $`\lambda`$ its annual CDF at $`u`$ is $`e^{-\lambda}`$, so bound to `rated_catalog(catalog)` it
  resolves at threshold $`u`$. The definition writes the `CompetingRisks` as Numerics' own `Distribution` element (its
  components nested), which `UnivariateDistributionFactory.CreateDistribution` reads back, and records it in
  `to_dict` as its components and settings.

The fit records `minimum_pattern_depth = u`, the parametric design's coherence rule. Below $`u`$ it says nothing: the
recipe's default keeps the storms there at their catalog rates (`below_threshold` `empirical`; see
[Parametric storm transposition](../technical-reference/parametric-sst.md#the-tail-splice)). `splice(table)` reports
the splice at $`u`$ (`TailSplice`: the parent's rate against the catalog's rate of pairs above $`u`$, and the parent's rate
share above the deepest pair), and `check_design(design)` refuses a design whose `minimum_pattern_depth` is not $`u`$.

## In a study

`parent.kind: catalog-pooled-gpd` (with `parent.threshold`, a number or `score-test` with
`parent.threshold_candidates`, and `parent.season` `pooled` or `seasonal`) selects this parent;
`stochastics.recipe.study.resolve_parent` fits it on the study's kernels at the critical duration and resolves its event
law at the re-rated catalog. `sampling.design: parametric` then draws its recipe in annual strata or Poisson years
(`stochastics.recipe.sst.generate_sst_fixed_quota` with `weight_scope="fixed-quota-annual"`, or
`generate_sst_poisson_years`); the guide [Parametric storm transposition](../guides/parametric-sst.md) walks through it.

## The weighted fits

!!! note "Temporary stopgap"
    `weighted_gpd_mle`, `fit_point_process` and `point_process_log_likelihood` are local stopgaps: RMC.Numerics 2.4 is to
    provide weighted GPD and point-process fits. When it ships, these functions delegate to Numerics and their tests
    become parity checks of the Numerics results.

RMC.Numerics has no weighted GPD fit and no point-process fit, so `weighted_gpd_mle` maximizes
$`\sum_i w_i \log g(x_i)`$ on Numerics' GPD density with Numerics' Nelder-Mead; with unit weights it maximizes the
likelihood of `GeneralizedPareto.fit_known_location`. With the change points fixed the point-process likelihood
separates by season and, reparameterized as $`(\Lambda_j(u), \sigma_j + \xi_j(u - \mu_j), \xi_j)`$, is a Poisson count
times a GPD likelihood, so `fit_point_process` takes each season's weighted GPD fit and its count over its exposure and
maps them to the GEV by Madsen's formula. `point_process_log_likelihood` is BestFit's exact-data likelihood with
weights.

## Limits

- Pairs of one storm are dependent and storms cluster in a year: the fits are independence likelihoods, consistent for
  the parameters, and no standard errors are reported.
- The pooled law has a heavier tail than a fit to storm marks; a storm's lower placements fill its body.
- The change points are BestFit's histogram defaults or stated ones, held fixed; they are not estimated.

::: stochastics.transposition.basin_parent
