# Storm-transposition designs

Stochastic storm transposition (SST) builds a regional catalog of observed storms, moves each storm to every
admissible position over the watershed, and reads the frequency of the watershed's response from the weighted
(storm, placement) pairs. This page states the nominal measure of those pairs and the sampling designs that
draw from it: the fixed-quota designs of the reference `StormTranspositionSimulation` driver
(`stochastics.transposition.designs`, generated as recipes by `stochastics.recipe.sst.generate_sst_fixed_quota`)
and the IID event samplers (`stochastics.sampling`). How weighted events become a curve is on
[Frequency estimators](estimators.md). The API and contract detail is on
[Storm transposition kernels](../reference/transposition.md), [SST samplers and products](../reference/sst-events.md)
and [Storm-transposition recipes](../reference/sst-recipes.md).

## Mathematical formulation

**Catalog and exposure.** Storm $`j = 1, \dots, n`$ was observed over an exposure window of $`Y_j`$ years; its
exposure rate is $`a_j = 1 / Y_j`$. The catalog's storm arrival rate is $`\Lambda = \sum_j a_j`$ for a record-count
catalog (for equal windows $`Y`$, $`\Lambda = n / Y`$), or a declared or calibrated rate.

**Placements and depths.** $`V_j`$ is storm $`j`$'s placement set: the placements of the watershed's anchor cell
for which the shifted watershed lies inside the transposition domain (each cell's watershed weight at most the
domain weight) and whose shifted watershed bounding box lies inside the storm's footprint. With watershed cell weights $`\omega_i`$ (area fractions, the
climatology adjustment folded in) and the storm's time-collapsed field $`c_j`$, the basin-average depth of pair
$`(j, \rho)`$ at multiplier $`\mu`$ is

```math
d_{j\rho}(\mu) = \mu \, \frac{\sum_i \omega_i \, c_j[\ell_i(\rho)]}{\sum_i \omega_i}, \qquad (1)
```

$`\ell_i(\rho)`$ being the storm cell under watershed cell $`i`$ at placement $`\rho`$; the sum runs in watershed-cell
order. A peak-duration depth table replaces $`c_j`$ by the storm's maximum $`D_c`$-hour accumulation.

**Nominal measure.** A storm occurrence picks a storm in proportion to its exposure rate and a placement
uniformly:

```math
\mu(j, \rho) = \frac{a_j}{\sum_k a_k} \cdot \frac{1}{|V_j|}, \qquad \rho \in V_j. \qquad (2)
```

The per-storm exceedance of a response level $`x`$ is $`S(x) = \sum_{j,\rho} \mu(j, \rho) \, \mathbf 1(v_{j\rho} \gt x)`$,
and with storm occurrences arriving as a Poisson process at the basin rate
$`\Lambda_b = p_{\text{hit}} \Lambda`$ (the thinning probability $`p_{\text{hit}}`$ is 1 for spatial catalogs) the
annual exceedance probability is

```math
\mathop{\mathrm{AEP}}(x) = 1 - \exp\!\big(-\Lambda_b \, S(x)\big). \qquad (3)
```

`TranspositionEnumeration` evaluates (2) and (3) exactly over every pair when the response is the depth itself;
a routed response needs sampling.

### Fixed-quota designs

A fixed-quota design partitions the pairs into $`K`$ strata of mass $`\pi_s`$, draws $`E_s`$ events per stratum from
the measure conditioned on the stratum, and gives each event the weight $`\pi_s / E_s`$ (unit raw weights). Every
event is one storm draw from the `Storms` stream and one placement draw from `Placements`; a storm draw inverts
the stratum's max-normalized cumulative table at $`u \cdot c_{\text{last}}`$ (the first member whose cumulative
weight strictly exceeds it), and a placement draw is $`\text{placements}[\min(\lfloor v N \rfloor, N - 1)]`$.

**`UniformTranspositionDesign(K)`.** The storms are ranked by their catalog (source) basin-average depth and cut
into $`K`$ contiguous rank groups of near-equal size (the remainder to the deepest groups). Then

```math
\pi_s = \frac{\sum_{j \in s} a_j}{\sum_k a_k}, \qquad
P(j \mid s) = \frac{a_j}{\sum_{k \in s} a_k}, \qquad P(\rho \mid j) = \frac{1}{|V_j|}. \qquad (4)
```

$`K = 1`$ is classical SST: equal-exposure storms are drawn uniformly. The strata use the storms' catalog depths,
not their depths over the watershed, so they need not separate the basin response.

**`EnumeratedDepthDesign(K, shallow, deep)`.** Every storm must hold at least one valid placement (`prepare`
refuses a storm without one, which would lie in no band). Every pair depth is enumerated once and
the pairs are cut into depth bands at exceedance-mass targets that descend geometrically from the shallow to the
deep target,

```math
\tau_s = \exp\!\Big(\ln \tau_{\text{deep}} + (\ln \tau_{\text{shallow}} - \ln \tau_{\text{deep}})
\,\frac{K - 1 - s}{K - 2}\Big), \qquad \tau_1 = \tau_{\text{shallow}}, \ \tau_{K-1} = \tau_{\text{deep}}, \qquad (5)
```

each boundary $`b_s`$ being the smallest enumerated depth whose exceedance mass does not exceed $`\tau_s`$. With
$`K = 2`$ there is one boundary, $`\tau_1 = \tau_{\text{shallow}} = \tau_{\text{deep}}`$, and (5) has no interpolation, so
the two targets must be equal; distinct targets with $`K = 2`$ are refused. Stratum
$`s`$ holds the pairs with depth in $`[b_s, b_{s+1})`$; with $`n_{j,s}`$ the number of storm $`j`$'s placements in the
band,

```math
\pi_s = \sum_j \frac{a_j}{\sum_k a_k} \frac{n_{j,s}}{|V_j|}, \qquad
P(j \mid s) \propto a_j \frac{n_{j,s}}{|V_j|}, \qquad P(\rho \mid j, s) = \frac{1}{n_{j,s}}. \qquad (6)
```

This is (2) conditioned on the band, so the raw weights are identically 1; stratum 0 absorbs the normalization
residual. $`K = 1`$ reproduces the uniform design when every storm has a valid placement.

**`ParametricTranspositionDesign`.** The storms supply patterns and a parent law supplies magnitudes. The
eligible pairs (peak-duration depth above `minimum_pattern_depth`), sorted by depth, fill bands $`b`$ with
cumulative nominal-mass intervals $`[L_b, U_b)`$ (a tie group stays in one band, so a band can be empty). An event
of band $`b`$ draws a storm and a placement within the band and a magnitude whose event survival lies in the
band's matched parent interval,

```math
s = (1 - U_b) + (U_b - L_b)(1 - w), \qquad X = G^{-1}(1 - s), \qquad
\mu = X / d_{j\rho}, \qquad (7)
```

with $`w`$ from the `Multipliers` stream and $`G`$ the parent's event (Poisson-GPD) distribution at the catalog's
operative rate; the pattern is scaled by $`\mu`$ ([pattern scaling](rainfall-frequency.md#mathematical-formulation),
equation 7). An annual GEV parent maps exactly, at the catalog's operative rate, to its Poisson-GPD event margin
with the shape preserved (Madsen et al. 1997); the map is exact only for the process the margin describes. With a `MagnitudeStratification` the strata are its bins over the parent probability, and a nonzero
`pattern_depth_exponent` $`\gamma`$ proposes patterns by $`\mu(j, \rho) \, d_{j\rho}^{\gamma}`$, so the raw weight is the
conditional pattern ratio. This is the `rank-band` pattern pairing; under the default `knn` pairing the magnitude is
drawn first and its pattern from its donor set, the storms nearest it in severity
([pattern pairing](parametric-sst.md#pattern-pairing)), with raw weight 1 unless $`\gamma`$ tilts the donor set.

**Weights.** Under unit raw weights the event weight is $`\pi_s / E_s`$. A design with raw weights $`r_e`$ (the
parametric design with $`\gamma \ne 0`$) uses

```math
w_e = \pi_s \frac{r_e}{\sum_{k \in s} r_k}, \qquad (8)
```

the stratum sum accumulated left to right: a self-normalized ratio estimate within the stratum, consistent with an $`O(1/E_s)`$ bias.

### IID event samplers

`SstEventSampler` draws storm occurrences independently: a band $`b`$ from a proposal $`q_b`$ (the nominal masses
$`\pi_b`$ by default), a storm and a placement within it as above, and a magnitude by (7). The event's likelihood
ratio is

```math
L_e = \pi_b / q_b, \qquad (9)
```

and the conditional (within-band) ratio is 1. Synthetic years hold $`N_y = F^{-1}_{\text{Poisson}(\Lambda)}(u_y)`$
events (`IndependentEvents:YearCounts`), and a year's weight is the product of its events' ratios. The
annual-maximum sampler instead draws one annual non-exceedance $`F`$ per synthetic year and maps it to the event
survival $`-\ln(F) / \Lambda`$. These recipes carry the `iid-event` and `annual-maximum` weight scopes; the
fixed-quota rows (`fixed-quota-event`) are stratum contributions, not IID events, and are refused as such
(`fixed-quota-as-iid`).

## Numerical implementation

- Selection tables are max-normalized running sums, so an equal-exposure table is a run of exact integers and
  the storm draw is bit-identical across platforms. Band tables of the event sampler are Kahan-compensated.
- Pair depths (1) are sequential sums in watershed-cell order from a zero accumulator; placements run in
  parallel threads without changing a bit ([Determinism](../determinism.md)).
- In `PointEstimate` each stream is one table of $`\sum_s E_s`$ values; in `FullUncertainty` realization $`r`$ draws
  from entry $`r`$ of the stream's seed vector, through the realization's catalog variant (year-block bootstrap)
  or arrival rate when a knowledge source is configured.
- An event whose basin depth is below `minimum_basin_depth` is a sampled non-exceeding draw (`status = 2`) that
  keeps its weight.

## Parameters

| Symbol or argument | Meaning | Range | Units (US / SI) |
|---|---|---|---|
| $`Y_j`$ (`ExposureYears`) | storm's exposure window | positive | years |
| $`\Lambda`$ | catalog arrival rate | positive | storms per year |
| $`p_{\text{hit}}`$ | basin hit (thinning) probability | (0, 1] | dimensionless |
| $`K`$ (`strata_count`) | strata | $`\ge 1`$ | count |
| $`E_s`$ (`events_per_stratum`) | events per stratum | positive | count |
| $`\tau_{\text{shallow}}, \tau_{\text{deep}}`$ | tail-mass targets | $`0 \lt \tau_{\text{deep}} \le \tau_{\text{shallow}} \lt 1`$ | dimensionless |
| $`d_{j\rho}`$ | basin-average depth | $`\ge 0`$ | in / mm |
| `band_probability_ends` | cumulative band ends of the parametric design | increasing, last 1 | dimensionless |
| $`\gamma`$ (`pattern_depth_exponent`) | pattern proposal exponent | finite | dimensionless |
| $`D_c`$ | critical duration of the peak-duration table | positive | h |

## Assumptions and limitations

- Storm occurrences arrive as a Poisson process and the catalog's storms, with their exposure windows, represent
  the regional storm population; transposition assumes the domain is meteorologically homogeneous once the
  climatology adjustment is applied. These are the assumptions of SST itself (Wright et al. 2013, 2020) and are
  not tested by this package.
- The fixed-quota designs estimate the per-storm law (2); their rows are not IID events and cannot be read as
  Poisson years.
- The parametric design's bands align pattern depth with parent magnitude (a comonotone pairing within bands);
  the multiplier is unbounded above, so a very rare magnitude can scale a shallow pattern strongly.
- The depth-rank strata of `UniformTranspositionDesign(K)` gave no variance reduction on the validation
  problem; `EnumeratedDepthDesign` is the variance-reducing nonparametric design.

## Validation

| Evidence | Kind | Where |
|---|---|---|
| Every design against the exact enumeration and plain Monte Carlo on synthetic catalogs with a known truth, including both normalizations and the Kish sizes | numerical verification | [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) |
| The joint (storm, placement, multiplier) measure each design delivers (stratum mass times draw probabilities times raw weight) equals the exactly enumerated nominal law at every pair, on a finite world with unequal exposure and placement counts; for parent strata under a pattern tilt, each band's proposal times its ratio is the nominal conditional law, multipliers are target over depth, and weights are parent weight times ratio (1e-12) | exact enumeration | `tests/transposition/test_design_joint_measures.py` |
| The analyzer's ceiling and frequency reads against the committed pointwise-cap record (100,000 lab worlds) | numerical verification | [Analyzer, rate calibration, assembler](../reference/analyzer.md) |

**Scientific validation of storm transposition on a real basin is unqualified.**

## References

- Wright, D. B., Smith, J. A., Villarini, G., and Baeck, M. L. (2013). Estimating the frequency of extreme
  rainfall using weather radar and stochastic storm transposition. *Journal of Hydrology*, 488, 150-165.
- Wright, D. B., Yu, G., and England, J. F. (2020). Six decades of rainfall and flood frequency analysis using
  stochastic storm transposition: review, progress, and prospects. *Journal of Hydrology*, 585, 124816.
- Madsen, H., Rasmussen, P. F., and Rosbjerg, D. (1997). Comparison of annual maximum series and partial
  duration series methods for modeling extreme hydrologic events: 1. At-site modeling. *Water Resources
  Research*, 33(4), 747-757.
- Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley.
