# Parametric storm transposition

Parametric storm transposition keeps the catalog's storms as space-time patterns and takes the magnitude of each
synthetic event from a parent distribution of basin-average depth at the critical duration [5], [6]. This page states
how each kind of parent becomes an event law, how a magnitude is paired with a pattern and scaled, the two annual
layouts of the parametric recipe (`stochastics.recipe.sst`) with their weights, the rule below the parent's threshold,
and the rainfall check that reads a recipe without a runoff model (`stochastics.recipe.parametric`). The parent fitted
to the catalog's pooled pairs is on [Basin-average parent of pooled pairs](../reference/basin-parent.md), the nominal
pair measure and the fixed-quota event layout are on [Storm-transposition designs](sst-designs.md), and the pattern
law is on [kNN pattern pairing](knn-pattern-pairing.md).

## Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`D_j = D(s, x)`$ | Critical-duration basin-average depth of pair $`j`$, storm $`s`$ at placement $`x`$ |
| $`p_j`$ | Nominal pair probability (exposure-weighted storm times uniform placement), $`\sum_j p_j = 1`$ |
| $`R`$ | The catalog's operative storm rate, storms a year |
| $`G`$ | The parent's annual-maximum distribution function |
| $`\lambda`$ | The parent's event rate: events above its threshold a year |
| $`u`$ | The parent's event threshold |
| $`S`$ | The parent's event survival function above $`u`$, $`S(u) = 1`$ |
| $`Q(s)`$ | The event magnitude at event survival $`s \in (0, 1]`$ |
| $`F`$ | An annual non-exceedance probability |
| $`\mu, \psi, \xi`$ | GEV location, scale and shape (hydrologic sign: $`\xi \gt 0`$ is a heavy upper tail) |
| $`\sigma`$ | GPD scale |
| $`f`$ | Areal-reduction factor at the critical duration |
| $`\pi_k`$, $`E_k`$ | Mass and row count of parent stratum $`k`$ |
| $`r_i`$ | Conditional pattern likelihood ratio of row $`i`$ (1 without a tilt) |

### Annual law and event law

Parent events arrive as a Poisson process at rate $`\lambda`$ with independent magnitudes of survival $`S`$ above $`u`$
(the threshold-exceedance model of [3], [4]), so the annual maximum has

```math
G(x) = \exp\!\big(-\lambda\, S(x)\big), \qquad x \ge u. \qquad (1)
```

Every parent is resolved at a bound catalog (`RainfallParentDefinition.resolve`) into an event law
$`(u, \lambda, S, Q)`$ that satisfies (1). The rate is the catalog's operative rate $`R`$ (for a bootstrap multiset of
storms, the multiset's exposure sum), except in the negative-floor case of (5).

### The annual GEV

`RainfallParentDefinition.annual_gev(location, scale, shape, ...)` states

```math
G(x) = \exp\!\Big\{-\big[1 + \xi (x - \mu)/\psi\big]^{-1/\xi}\Big\}, \qquad (2)
```

and resolves to the Poisson–GPD event law at $`\lambda = R`$ by the exact Madsen map [1] (`poisson_gpd_from_gev`),
which keeps the shape:

```math
\sigma = \psi\, \lambda^{-\xi}, \qquad u = \mu - \sigma\, \frac{\lambda^{\xi} - 1}{\xi}, \qquad
S(x) = \big[1 + \xi (x - u)/\sigma\big]^{-1/\xi}. \qquad (3)
```

The inverse, `gev_from_poisson_gpd`, is $`\psi = \sigma \lambda^{\xi}`$, $`\mu = u + \sigma(\lambda^{\xi} - 1)/\xi`$, with the
limit $`\mu = u + \sigma \ln \lambda`$ at $`\xi = 0`$; both forms evaluate $`(\lambda^{\xi} - 1)/\xi`$ through
$`\mathop{\mathrm{expm1}}(\xi \ln \lambda)/\xi`$, so they stay accurate as $`\xi \to 0`$. `shift_gev_rate` composes the two
to move a GEV fitted at one rate to another through the invariant margin. A GEV whose threshold (3) is negative at
the catalog's rate is refused.

### Generic annual laws

`RainfallParentDefinition.annual_distribution(distribution, ...)` accepts any annual law with a Numerics XML form: the
four-parameter kappa [7] (`pynumerics.distributions.KappaFour`), a regional growth curve, or the maximum
of seasonal GEVs (a `CompetingRisks` maximum, the seasonal basin parent). The event law is read through (1) at the
catalog's rate:

```math
u = G^{-1}\!\big(e^{-\lambda}\big), \qquad Q(s) = G^{-1}\!\big(e^{-\lambda s}\big), \qquad
S(x) = -\ln G(x) / \lambda, \quad x \ge u. \qquad (4)
```

The event survival is the annual law's negative log divided by the rate, so $`\exp(-\lambda S(x)) = G(x)`$ holds
identically above $`u`$. When $`G^{-1}(e^{-\lambda}) \lt 0`$ the event law is that of the annual law's positive depths:

```math
u = 0, \qquad \lambda_0 = -\ln G(0) < \lambda, \qquad Q(s) = G^{-1}\!\big(e^{-\lambda_0 s}\big), \qquad
S(x) = -\ln G(x) / \lambda_0, \qquad (5)
```

with no-event probability $`e^{-\lambda_0} = G(0)`$; then $`\exp(-\lambda_0 S(x)) = G(x)`$ for $`x \ge 0`$ and the annual law is
unchanged. A law with no mass above zero is refused, and so is one whose quantile cannot resolve $`e^{-\lambda}`$ (a
probability that rounds to 0 or 1).

### A point-depth parent and the areal-reduction factor

An Atlas 14 annual GEV [8] describes point depth. `areal_parent(point, arf, D, units)` makes the basin-average parent
$`X_{\text{basin}} = f\, X_{\text{point}}`$ by multiplying the fitted GEV's location and scale by the factor and keeping
its shape:

```math
\mu_{\text{basin}} = f \mu_{\text{point}}, \qquad \psi_{\text{basin}} = f \psi_{\text{point}}, \qquad
\xi_{\text{basin}} = \xi_{\text{point}}, \qquad (6)
```

so every annual quantile is $`f`$ times the point quantile. The factor is read at the critical duration $`D`$ from a
published duration curve (`estimate_areal_reduction`) or given as one number in $`(0, 1]`$. It enters there once and
nowhere else: `RainfallParentDefinition` applies none, and the design scales each pattern to the parent's basin
magnitude, so the catalog's normalization changes the patterns' depths and multipliers, never the targets. The result
is an `annual_gev` definition and resolves by (3). Beyond 72 hours a factor read from the published curve holds the
3-day value, which understates the basin depth, and `areal_parent` returns that warning (`three_day_hold_warning`).

### The Poisson–GPD event parent

`RainfallParentDefinition.pot_gpd(threshold, scale, shape, reference_arrival_rate, ...)` states the event law itself,
$`S(x) = [1 + \xi(x - u)/\sigma]^{-1/\xi}`$ at the reference rate $`\lambda`$. Its annual law is the GEV of the Madsen
map (inverse of (3)), exact at and above $`u`$ and undefined below it. The reference rate must equal the catalog's
operative rate to a relative $`10^{-12}`$; the parent is never re-thresholded, so a catalog is bound at the parent's
rate (`BasinParentFit.rated_catalog`). The pooled basin parent is of this form, fitted on the pairs' own depths at
$`\lambda = R \sum_{D_j \gt u} p_j`$.

The Madsen map is exact only for the process the margin was fitted to. Mapping a GPD of storm marks (each storm's
depth at its source placement) to the basin through the thinned rate,

```math
G_{\text{basin}}(x) \overset{?}{=} \exp\!\big(-\lambda\, p_{\text{hit}}\, S_{\text{mark}}(x)\big), \qquad (7)
```

is exact only for a fixed-footprint (top-hat) storm, whose basin depth equals its mark at every placement that hits
the basin. Real storms fall off from their centres, the basin depth of a hit is below the mark, and on real catalogs
(7) overstated basin depths by 19 to 36 %. The package therefore fits basin parents on basin-average pair depths and
offers no mark form.

### Scaling

A parent magnitude $`y`$ is carried by a pair $`j`$ chosen by the pattern pairing, scaled by the common factor

```math
m = y / D_j, \qquad (8)
```

so the scaled pattern's critical-duration basin-average depth is $`y`$ (`compute_scale_factor`; under the
peak-duration-window scaling mode the factor applies to the window and the recorded depth is the actual global peak
of the scaled series). The parent is a law of the pair's own basin-average depth, so (8) maps the parent's variable
onto itself.

### Pattern pairing

The design's `pattern_pairing` chooses which pairs may carry $`y`$. Under `knn`, the default, the pattern is drawn from
the magnitude's donor set $`N_K(y)`$, the severity-nearest pairs on the log-depth axis holding at least $`K`$ distinct
storms (`pattern_neighbours`, default 50), in proportion to their donor masses $`m_j`$:

```math
q(j \mid y) = \frac{m_j\, \mathbf 1[j \in N_K(y)]}{\sum_{i \in N_K(y)} m_i}. \qquad (9)
```

This law is part of the target model, so an untilted row's conditional ratio is exactly 1; a depth or site tilt
within $`N_K(y)`$ records its ratio $`r_i = q(j \mid y)/q_{\text{tilt}}(j \mid y)`$. Under `rank-band`, the rule of every
recipe recorded without `pattern_pairing`, the eligible pairs sorted by depth fill bands of the requested nominal mass
and a magnitude takes its pattern from the band whose matched parent interval holds its event survival. The donor set,
the tilts, the diagnostics and the refusals are on [kNN pattern pairing](knn-pattern-pairing.md).

### The annual-strata layout

`generate_sst_fixed_quota(..., weight_scope="fixed-quota-annual")` stratifies the annual non-exceedance $`F`$ into the
bins of a `MagnitudeStratification` [9]. Each row is one synthetic year: $`F_i`$ is drawn in its bin by the within-bin
rule, its target is $`G^{-1}(F_i)`$ (through the event law, $`Q(-\ln F_i / \lambda)`$), and its pattern is drawn by the
pairing. A row carries

```math
w_i = \omega_i\, r_i, \qquad \sum_{i \in k} \omega_i = \pi_k, \qquad (10)
```

$`\omega_i`$ being the rule's weight ($`\pi_k / E_k`$, or $`\pi_k g(z_i) / \sum_{l \in k} g(z_l)`$ under
`importance_weighted`), and the rows integrate the annual curve directly:

```math
\widehat{\mathop{\mathrm{AEP}}}(x) = \sum_i w_i\, \mathbf 1(v_i > x), \qquad (11)
```

for any response $`v`$ of the scaled event, with no Poisson link. The pattern ratio $`r_i`$ is not renormalized within a
bin. A year whose $`F_i \lt e^{-\lambda}`$ (survival above one) holds no parent event: the empty-year atom, or the
`empirical` catalog event of (15).

With equal weights in a bin the variance is the stratified binomial form
$`\sum_k \pi_k^2\, \hat q_k (1 - \hat q_k) / (E_k - 1)`$ [2]. Under a tilt the weights of a bin differ and (11) has the
stratified variance with each stratum's sample variance [2, Sec. 5.3]:

```math
\widehat{\mathop{\mathrm{Var}}}(x) = \sum_k \frac{E_k Q_k(x) - T_k(x)^2}{E_k - 1}, \qquad
T_k = \sum_{i \in k,\, v_i > x} w_i, \qquad Q_k = \sum_{i \in k,\, v_i > x} w_i^2, \qquad (12)
```

which reduces to the binomial form for equal weights (`StratifiedAnnual(weighted_errors=True)`). It is the variance of
the unnormalized sum. The `importance_weighted` magnitude rule uses a different denominator.
Let $`a_i`$ be the normalized magnitude share within a bin, $`b_i`$ the conditional pattern
likelihood ratio and $`I_i`$ the exceedance indicator. Then $`w_i=\pi_k a_i b_i`$.
The linearized contribution to variance for complete responses is

```math
V_k=\frac{E_k}{E_k-1}\sum_{i\in k}\left(w_i I_i-a_i T_k\right)^2.
```

The magnitude shares sum to one within the bin. With nominal patterns, all hits or all misses
in a bin give zero conditional sampling error. A pattern tilt can leave nonzero error even when
all draws exceed. The CLI recognizes nominal magnitude normalization in older SST recipes too.

With `renormalize_within_bin`, define $`T=\sum_i w_i`$, $`O=\sum_i w_i D_i`$ for
observed-row indicators $`D_i`$, and $`H=\sum_i w_i I_i`$. A known dry draw is observed and
has zero hit. For $`O\gt 0`$ the estimate is $`TH/O`$. For the joint proposal, replace the
quantity inside the square by its derivative with respect to the multiplicity of draw $`i`$,

```math
\frac{H}{O}\bigl(w_i-Ta_i\bigr)
+\frac{T}{O}\,w_i\left(I_i-\frac{H}{O}D_i\right).
```

The sum of the bin variances gives the event-scale variance before annualization. This is a
Monte Carlo standard error conditional on the forcing model. The linearization does not remove
finite-sample ratio bias. The regression tests in `tests/postprocess/test_sampling_scope.py`
compare these derivatives with direct perturbations of the draw multiplicities.
The standard error of the level $`x_a`$ at an AEP $`a`$ inverts the curve's one-standard-error interval,
$`\tfrac12\big(x(a - s_a) - x(a + s_a)\big)`$ (`survival.level_standard_errors_at`), the delta method $`s_a / f_M(x_a)`$
where the curve is smooth, without a density estimate.

### The Poisson-years layout

`generate_sst_poisson_years` draws $`N_y \sim \mathop{\mathrm{Poisson}}(\lambda)`$ parent events in each of $`Y`$ synthetic
years (another count law through `arrivals`), each a magnitude and its paired pattern. Without parent strata the
events are the `SstEventSampler` batch with nominal band proposals; with parent strata the bins of $`S`$ are extended
through 0 and 1 and drawn from an IID proposal $`a_b`$ (`proposal_probabilities`, default the nominal masses
$`\pi_b`$), the survival uniformly within the bin. Each parent event carries its full likelihood ratio, and a year the
product of its events' ratios:

```math
L_e = \frac{\pi_{b(e)}}{a_{b(e)}}\, r_e, \qquad W_y = \prod_{e \in y} L_e, \qquad
\widehat{\mathop{\mathrm{AEP}}}(x) = \frac{1}{Y} \sum_{y=1}^{Y} W_y\, \mathbf 1(M_y > x), \qquad (13)
```

$`M_y`$ the year's largest response (`weight` holds $`L_e`$, `log_weight` its logarithm; `PoissonEvents` reads both the
ordinary form (13) and its self-normalized alternative). With nominal proposals and no tilt every $`L_e = 1`$ and (13) is
the binomial share of exceeding years, variance $`\hat a (1 - \hat a)/Y`$.

An annual-maximum parent (an annual GEV, a kappa, an Atlas 14 GEV times a factor, a seasonal maximum) runs in
Poisson years through its event law (3) or (4) at its event rate, $`\lambda`$ or $`\lambda_0`$: the counts are Poisson at
that rate and the event survival is $`-\ln G(x)/\lambda`$, so by (1) the largest of a year's events follows $`G`$ exactly at
and above $`u`$, and a year without an event (probability $`G(u) = e^{-\lambda}`$) has maximum zero. The rate only spreads
the annual law over the year's events; a larger $`\lambda`$ gives more, smaller events and the same annual curve.

### Exact, unbiased and quadrature

- **Annual strata.** The rows are a finite-bin quadrature of $`G`$ and (11) inherits the within-bin rule's properties
  ([Magnitude stratification](magnitude-stratification.md)). Under `uniform_in_probability` and
  `stratified_in_probability` the estimate is unbiased at every level inside the interior bins. Under
  `uniform_in_variate` and `midpoint` it is a quadrature, exact in expectation only at the inner bin edges and biased
  between them. Under `importance_weighted` each bin self-normalizes, a ratio estimate with an $`O(1/E_k)`$ bias. A
  level inside the first or last bin carries the end-bin error under every rule.
- **Pattern ratios.** A tilted row's ratio $`r_i`$ has expectation one under its proposal and is not renormalized, so
  it adds variance and no bias; the magnitude part keeps the rule's property.
- **Poisson years.** The events are IID and carry full likelihood ratios: (13) is unbiased with nominal proposals and
  an ordinary importance-sampling estimate otherwise; its self-normalized alternative is a ratio estimate.
- **The parent maps.** (3) and (4) are exact identities of the annual law at and above $`u`$; (7) is not.

### Which layout

Both layouts reproduce the parent's annual curve of basin-average rainfall. They differ in the events they route.
**Annual strata** route one storm per synthetic year, the year's largest, with magnitudes in strata of $`F`$, which
places rows deep in the tail cheaply; a flow, stage or pool curve read from them is valid only where the year's
largest rainfall event also makes the year's largest response, which holds at the rare end. **Poisson years** route
every event of each synthetic year, so the response's annual maximum is taken over all of them: use them for flow
frequency at the frequent end, for responses that accumulate over a year's events, and with per-year initial
conditions. They cost about $`\lambda`$ routed events a year and reach an AEP $`a`$ only with about $`1/a`$ years per
exceedance unless the bins are proposed by importance.

### Below the threshold

The parent says nothing below $`u`$. Three rules are offered (`BELOW_THRESHOLD_RULES`):

- `empirical` (the default): the pairs at or below $`u`$ keep the rate the parent does not take, as below.
- `zero-event`: a year without a parent event has no rain.
- `scale` (annual strata of an analytic parent only): the continuous GEV below $`u`$.

Under `empirical`, the storm rate the parent does not take, $`R - \lambda`$, stays with the pairs at or below
$`u`$ in proportion to their nominal probabilities, each pair of positive depth at rate

```math
c\, p_j, \qquad c = \frac{R - \lambda}{\sum_{D_j \le u} p_j}. \qquad (14)
```

For the pooled basin parent $`\lambda = R \sum_{D \gt u} p`$, so $`c = R`$ and every pair keeps its catalog rate. In Poisson
years these pairs are added as unscaled events of weight 1. In annual strata a year with $`F \lt e^{-\lambda}`$ takes
the pair whose depth is that year's maximum among them, the smallest pair depth $`x`$ with

```math
c \sum_{x < D_j \le u} p_j \;\le\; -\ln F - \lambda, \qquad (15)
```

or no rain when $`-\ln F - \lambda`$ reaches their whole rate. An annual parent resolved at the catalog's own rate
leaves no rate below $`u`$, and one resolved at $`\lambda_0`$ has $`u = 0`$, so neither adds a catalog event.

### The tail splice

For the pooled basin parent the `empirical` rule and the design's pattern cutoff (`minimum_pattern_depth` $`= u`$)
splice one event-rate curve at $`u`$:

```math
\Lambda(x) = \begin{cases} R \sum_{D_j > x} p_j, & x < u, \\ \lambda\, S(x), & x \ge u, \end{cases}
\qquad \lambda = R \sum_{D_j > u} p_j, \qquad (16)
```

continuous at $`u`$ since $`S(u) = 1`$, so $`\exp(-\Lambda(x))`$ is one annual curve that every table and routed event reads.
`BasinParentFit.splice(table)` reports it (`TailSplice`: $`u`$, both rates above $`u`$ and their relative gap, the deepest
pair's depth, and $`S(\max D)`$ with its annual probability), and `BasinParentFit.check_design(design)` refuses a design
that scales another parent or whose `minimum_pattern_depth` is not $`u`$. The model-API operation
`sst-parametric-sample` applies the check to a `catalog-pooled-gpd` parent.

### The rainfall check

`parametric_rainfall_curves` reads every routed row on each scale: the basin (the row's `basin_average_depth`) and
every sub-basin mask (the critical-duration maximum of the scaled sub-basin hyetograph, `find_peak`). The curves
follow (11) or (13) under the recipe's scope, with the errors of (12) under a tilt and the level standard errors. It
also reports, by AEP band of the parent magnitudes, the median, 90th and 99th percentiles and maximum of the scale
factor (8) and the share of rows above the deepest pair, and the parent's event-rate share above the deepest pair,
$`S(\max D)`$, with its annual probability $`1 - \exp(-\lambda S(\max D))`$: the part of the curve no observed pattern
reached without scaling up. Scaling is unbounded and the diagnostic grades nothing.

## Numerical implementation

- **Event laws.** The GEV maps are the RMC.Numerics `GeneralizedExtremeValue.from_poisson_generalized_pareto` and
  `GeneralizedPareto.from_poisson_generalized_extreme_value`, with the hydrologic shape negated at the boundary
  (Numerics stores the Hosking sign). A generic annual law inverts $`G`$ through one Numerics `inverse_cdf` call per
  batch of rows; its threshold is $`G^{-1}(e^{-\lambda})`$, and $`\lambda_0`$ is $`-`$`log_cdf(0)`. A NaN quantile is passed to
  the event parent, which refuses its support.
- **Annual rows.** The rows are the parent sampler's fixed-quota bins (`SstParentSampler.sample_fixed_quota_bin`
  with `annual=True`) on the `Multipliers` (magnitudes) and `Storms` (patterns) streams; `Placements` is drawn and
  unread. An empty year is a sampled non-exceeding row (status 2) with storm, placement and pair $`-1`$ and zero depth,
  target and multiplier; it keeps its weight.
- **Poisson-year rows.** The parent events are `generate_sst_iid`, or under parent strata
  `generate_sst_parent_events` at scope `iid-event`, with `years`, bit for bit. The empirical events draw their yearly
  counts from `ParametricYears:BelowThresholdCounts` (the Numerics Poisson inverse CDF of one uniform a year) and
  their pairs from `ParametricYears:BelowThresholdPairs` (the pairs' compensated cumulative table, ascending depth,
  ties by pair index). Rows are in year order, a year's parent events first; a catalog event has stratum $`-1`$, weight
  1, target $`D_j`$ and multiplier `compute_scale_factor(D, D)`.
- **Replay columns.** `multiplier` is `compute_scale_factor(D[pair], target)` and `basin_average_depth` the design's
  `evaluate_basin_depth`, so a replaying model checks both bit for bit; `D[pair]` is always the pair's exact-order
  depth (`pair_peaks`). The inputs record `supplied_pair_depths_sha256` over the depths the recipe supplies.
- **Model settings.** A row below `minimum_basin_depth` is a sampled non-exceeding draw (status 2) that keeps its
  weight. Event-cadence slots (`u__`, `seed__`) are drawn in the single-pass layout, one table per slot stream at
  `derive_seed(master_seed, stream)`; a stream that collides with one of the recipe's is refused.
  `add_initial_conditions(..., per_year=True)` reads every row of a synthetic year from one record water year; an
  empty year of annual strata reads no state.
- **Scopes.** The post-processor reads `fixed-quota-annual` only with `StratifiedAnnual`, or with
  `WaterYearCells(count_law="annual")` when the recipe is laid over water-year cells, and no annualizing rate, and
  refuses to read fixed-quota rows as synthetic years or IID events (`fixed-quota-as-iid`).
- **The pair table.** The default `depth_method="fft"` correlates each storm's hourly fields with the watershed
  weights by real FFTs (`scipy.fft`), storms on up to eight threads, to rank the pairs into bands and donor sets.
  Pair order, nominal probabilities and dry pairs equal the generic table's; the depths carry an absolute error of
  the order of the machine epsilon times the storm's largest weighted sums, and wet pairs below $`10^{-12}`$ of their
  storm's deepest are evaluated exactly. A pair within round-off of a band edge may sit in the neighbouring band,
  which changes its eligibility, never a recorded depth or an AEP. `depth_method="exact"` evaluates every pair by
  the exact sums.
- **Exact depths once.** The generators collect every drawn pair of a run and evaluate their exact depths in one
  batched `pair_peaks` call, grouped by storm, so each storm's catalog block is read and decoded once per run, the
  storms decoded on worker threads (the decoder releases the GIL; values are added in storm order, so the result is
  the serial loop's). The table keeps each evaluated pair. `TranspositionDepthTable.save_exact_pairs` writes them to
  an exact-pair cache (contract `stochastics.transposition.exact-pairs` 1.0, `<context fingerprint>.exact-pairs.npz`
  beside the depth-table cache), merged with the pairs already in the file, and `cached` restores them through
  `load_exact_pairs`, so a later run of the study reads no block for a pair evaluated before. The loader refuses a
  file of another binding, a member that does not reproduce its digest, pair rows that are not strictly increasing
  rows of the table, non-finite or negative depths, and a pair that disagrees bit for bit with one the table holds;
  a refused file adds no value.
- **Shared preparation.** A study prepares its kernels and table once (`cached_prepared`,
  `TranspositionDepthTable.cached`). A design binds a prepared table (`bind_depth_table`, refusing another rainfall,
  geometry, placement order or duration), and a prepared design's `clone` shares its scaler, event sampler and parent
  sampler by reference: they are never changed after preparation except by lazily built tables that are deterministic
  functions of the binding, so preparing the copy again for the same kernels does nothing.
- **Cost.** On a pair table of about 16 million pairs with the kernels and table prepared, 10,000 annual-strata rows
  take about 15 s and 100,000 Poisson-year events about 20 s. On the Upper Trinity binding (459 storms of 143 hours on
  a 275 by 439 grid of 4-km cells, a 1,083-cell watershed, 15,991,560 pairs, 72-hour duration;
  `benchmarks/suite/t12_parametric_depth_table.py`, one 22-thread workstation under other jobs' load) the FFT table
  took 160 to 192 s and the exact table 164 to 166 s, each including a 36 s catalog validation; the FFT depths
  differed from the exact ones by at most 1.7e-14 absolute (1.4e-13 relative from 0.01 in up). From the caches the
  kernels load in 5.1 s and the table in 3.4 s with no block read, and the kNN index builds in 4.7 s.

## Parameters

| Symbol | Meaning | Valid range | US customary | SI | Python argument |
|---|---|---|---|---|---|
| $`\mu, \psi`$ | Annual GEV location and scale | $`\psi \gt 0`$; $`u \ge 0`$ at the catalog rate | in | mm | `annual_gev(location, scale, ...)` |
| $`\xi`$ | GEV or GPD shape (hydrologic sign) | finite | dimensionless | dimensionless | `shape` |
| $`u`$, $`\sigma`$ | GPD threshold and scale | $`u \ge 0`$, $`\sigma \gt 0`$ | in | mm | `pot_gpd(threshold, scale, ...)` |
| $`\lambda`$ | POT reference rate | $`\gt 0`$, equal to $`R`$ | events/yr | events/yr | `reference_arrival_rate` |
| $`G`$ | Generic annual law | a Numerics distribution with an XML form | in | mm | `annual_distribution(distribution, ...)` |
| $`f`$ | Areal-reduction factor | $`(0, 1]`$ | dimensionless | dimensionless | `areal_parent(point, areal_reduction, ...)` |
| $`D`$ | Critical duration | $`\gt 0`$ | h | h | `critical_duration_hours` |
| | Depth units of parent and catalog | identical | in | mm | `depth_units` |
| | Layout of a fixed-quota recipe | `fixed-quota-event`, `fixed-quota-annual` | | | `weight_scope` |
| $`E_k`$ | Rows per bin of annual strata | $`\ge 1`$ | count | count | `events_per_stratum` |
| $`K`$ (bins) | Parent strata | $`\ge 2`$ | count | count | `magnitude` (`MagnitudeStratification`) |
| $`Y`$ | Synthetic years of Poisson years | $`\ge 1`$ | years | years | `years` |
| $`a_b`$ | IID proposal over the parent bins | positive, sum 1 | dimensionless | dimensionless | `proposal_probabilities` |
| | Year count law | Poisson by default | | | `arrivals` |
| | Below-threshold rule | `empirical`, `zero-event`, `scale` | | | `below_threshold` |
| $`R`$ | Storm rate of the empirical rule | $`\gt 0`$ | storms/yr | storms/yr | `storm_rate` |
| | Pattern eligibility cutoff (strict) | $`\ge 0`$; $`u`$ for the pooled parent | in | mm | `minimum_pattern_depth` |
| | Routing skip threshold on basin depth | $`\ge 0`$ (0 off) | in | mm | `minimum_basin_depth` |
| | Pattern pairing | `knn`, `rank-band` | | | `pattern_pairing` |
| $`K`$ (storms) | Distinct storms of every donor set | $`1 \le K \le`$ eligible storms | storms | storms | `pattern_neighbours` |
| $`\gamma`$ | Depth tilt of the pattern draw | finite; parent strata only | dimensionless | dimensionless | `pattern_depth_exponent` |
| $`h`$ | Site tilt of the pattern draw | a `SiteMixture`; kNN and parent strata | dimensionless | dimensionless | `pattern_tilt` |
| | Band ends of the alignment bands | increasing, last 1 | dimensionless | dimensionless | `band_probability_ends` |
| | Pair-table method | `fft`, `exact` | | | `depth_method` |
| | Event-cadence slots of the routing model | uniform and seed slots | | | `slots` |

## Assumptions and limitations

- The parent describes basin-average depth at one critical duration under the study's normalization; sub-basin
  depths follow the catalog's patterns, not a fitted law.
- An annual law determines its event law only at a chosen rate: (4) spreads $`G`$ over Poisson events at the catalog's
  rate, which reproduces $`G`$ exactly but does not identify a physical event-magnitude law below the annual scale.
- A storm-mark GPD is not a basin parent (7); the Madsen map does not move a margin between processes.
- A point-depth parent needs an areal-reduction factor; a published curve held beyond 72 hours understates the basin
  depth.
- Patterns are paired by severity (or by band), and a magnitude far above the deepest pair scales a pattern beyond
  anything observed; the share above the deepest pair and the scale-factor diagnostic report it, and nothing bounds
  it. $`K`$ is a modelling choice.
- Annual strata represent one event a year and suit responses governed by the year's largest storm; Poisson years
  keep every event.
- The empirical rule assumes the pairs below $`u`$ keep their catalog law; a parent whose rate exceeds $`R`$ leaves no rate
  below $`u`$.
- Annual strata take no knowledge-uncertainty source, sampling plan or temperature blocks; Poisson years take an
  arrival model for the parent events only. Both layouts are `PointEstimate` only: annual strata in
  `FullUncertainty` are refused (code `sst-mode`), because the reference replay reads the annual scopes in
  point-estimate mode only.
- The tail bin of a `MagnitudeStratification` is refused under parent strata.

## Validation

- `tests/transposition/test_rate.py`: the Madsen map round-trips at $`10^{-12}`$ with the shape exact; the $`\xi = 0`$
  limit $`u + \sigma\ln\lambda`$ at $`10^{-15}`$ and the first-order expansion at $`\xi = 10^{-12}`$; rate shifts compose and
  equal the direct thinned map at $`10^{-12}`$; $`\exp(-\lambda S_{\text{GPD}}(x))`$ equals the GEV CDF at $`10^{-12}`$
  relative over a grid of rates, thresholds, scales and both shape signs, zero and $`\pm 10^{-9}`$ included; non-finite
  arguments are refused by name.
- `tests/recipe/test_annual_parent_poisson_years.py`: an annual kappa resolves to (4) at $`10^{-12}`$; the year maxima of
  40,000 Poisson years recover it within three binomial standard errors from AEP 0.5 to $`10^{-3}`$; every event is
  routed and none lies below $`u`$; the curve equals the annual-strata run within three combined standard errors; a
  negative-floor kappa resolves by (5) and recovers likewise; the study options select the layout for a `user`
  annual parent.
- `tests/recipe/test_areal_parent_once.py`: a point GEV times a factor gives every annual quantile times the factor,
  every target of annual strata is the factor times the point quantile and every routed basin depth its target,
  unchanged when the catalog's storms are scaled by 1.4; 96 hours warns of the 3-day hold, 24 and 72 hours do not.
- `tests/recipe/test_sst_annual_scopes.py`: annual rows are the parent sampler's annual draws bit for bit, targets
  are $`G^{-1}(F)`$, every replay identity holds bit for bit, Poisson-year decisions are the IID sampler's, empirical
  events lie at or below $`u`$ at the rate of (15), the minimum basin depth and slot columns behave as in the event
  scope, per-year initial conditions read one record water year, and the post-processor reads each scope as declared.
- `tests/recipe/test_parametric_rainfall.py`: the basin curve of annual strata against the parent's quantiles and the
  Poisson-year maxima of the pooled parent against its Madsen GEV, each within three Monte Carlo standard errors.
- `tests/recipe/test_parametric_standard_errors.py`: over 200 replicates of tilted annual strata the mean reported
  error (12) and the level errors lie within 10 % of the replicates' standard deviation; (12) equals the binomial form
  for equal weights at $`10^{-12}`$.
- `tests/recipe/test_sst_generators.py`: fixed-quota recipes replay the designs' event loop, parent recipes
  the parent-strata sampler rows and IID recipes the event-sampler rows; magnitude strata take their bin weights;
  likelihood scopes, unsupported modes and slot collisions are refused.
- `tests/recipe/test_parametric_generator_identity.py`: both generators keep their manifest fingerprint and event and
  strata SHA-256 across pairings, scaling modes, strata, tilts, a bin proposal and the empirical events (pinned on
  Windows; the parent quantiles are transcendental), and on every platform each row's basin depth equals the scalar
  `evaluate_basin_depth` bit for bit.
- `tests/recipe/test_site_tilt_recipes.py`: a site tilt keeps the untilted targets, multiplies the weight by the
  recorded ratio at $`10^{-13}`$ (annual strata) and adds its log to the event log-likelihood at $`10^{-12}`$ (Poisson
  years); tilted and untilted sub-basin exceedances agree within four combined standard errors.
- `tests/recipe/test_rank_band_support.py`: over an FFT table every routed row holds its pair's exact depth times its
  multiplier bit for bit, band-edge pairs are admitted, and an exponent beyond double precision is refused by name.
- `tests/recipe/test_poisson_years.py`: `lay_poisson_years` assigns events to $`\mathop{\mathrm{round}}(N/\lambda)`$ years from
  its own stream and keeps every other column; per-year initial conditions read one complete record water year.
- `tests/transposition/test_depth_table_fft.py`: the FFT table's pairs, probabilities and dry pairs equal the
  generic table's with depths within $`10^{-12}`$ relative, `pair_peaks` returns the generic depths bit for bit, and a
  parametric basin curve with FFT depths equals the exact run's within $`10^{-12}`$.
- `tests/transposition/test_depth_table_cache.py`: saved tables and exact pairs restore bit for bit and read no block;
  saving merges with the file into identical bytes; files of another binding, altered members, disagreeing pairs and
  exact tables are refused, a refused file adds no value, and a rebound table shares its evaluated pairs.
- `tests/transposition/test_tail_splice.py`: the pooled and seasonal parents' rates equal the catalog's rate above $`u`$
  exactly, the share above the deepest pair is $`S(\max D)`$, and `check_design` refuses another cutoff or parent.
- The kNN tests are listed on [kNN pattern pairing](knn-pattern-pairing.md#validation).

These are internal-consistency and known-truth checks on synthetic catalogs; no external benchmark is wired, and
scientific validation on a real basin is unqualified.

## References

1. H. Madsen, P. F. Rasmussen, and D. Rosbjerg, "Comparison of annual maximum series and partial duration series
   methods for modeling extreme hydrologic events: 1. At-site modeling," *Water Resources Research*, vol. 33, no. 4,
   pp. 747-757, 1997, doi:10.1029/96WR03848.
2. W. G. Cochran, *Sampling Techniques*, 3rd ed. New York: Wiley, 1977.
3. S. Coles, *An Introduction to Statistical Modeling of Extreme Values*. London: Springer, 2001,
   doi:10.1007/978-1-4471-3675-0.
4. A. C. Davison and R. L. Smith, "Models for exceedances over high thresholds," *Journal of the Royal Statistical
   Society: Series B*, vol. 52, no. 3, pp. 393-425, 1990, doi:10.1111/j.2517-6161.1990.tb01796.x.
5. D. B. Wright, J. A. Smith, G. Villarini, and M. L. Baeck, "Estimating the frequency of extreme rainfall using
   weather radar and stochastic storm transposition," *Journal of Hydrology*, vol. 488, pp. 150-165, 2013,
   doi:10.1016/j.jhydrol.2013.03.003.
6. D. B. Wright, G. Yu, and J. F. England, "Six decades of rainfall and flood frequency analysis using stochastic
   storm transposition: Review, progress, and prospects," *Journal of Hydrology*, vol. 585, 124816, 2020,
   doi:10.1016/j.jhydrol.2020.124816.
7. J. R. M. Hosking and J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*. Cambridge:
   Cambridge University Press, 1997, doi:10.1017/CBO9780511529443.
8. G. M. Bonnin et al. and S. Perica et al., *NOAA Atlas 14: Precipitation-Frequency Atlas of the United States*,
   vols. 1-12. Silver Spring, MD: NOAA National Weather Service, Hydrometeorological Design Studies Center,
   2004-2024.
9. C. H. Smith, "A robust and efficient stochastic simulation framework for estimating reservoir stage-frequency
   curves with uncertainty bounds," ANCOLD, 2018.

::: stochastics.recipe.parametric
