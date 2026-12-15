# Magnitude stratification

`stochastics.sampling.stratify.MagnitudeStratification` is the stratified magnitude sampler shared by the
rainfall-frequency (Mode 2) and volume-frequency (Mode 1) generators, the post-processor's bins and the
parametric storm-transposition design's parent strata. It is the sampler of the reference
`Forcing.Hazards.MagnitudeStratification` (the RMC 2022 stratified-sampling routine; unpublished, no public reference), built on RMC.Numerics
`Stratify.Probabilities`. The API is on [Magnitude stratification](../reference/magnitude-stratification.md).

## Mathematical formulation

**Range and importance variate.** The sampled non-exceedance range is
$`[p_{\min}, p_{\max}] = [1 - \text{max\_aep}, 1 - \text{min\_aep}]`$. An importance distribution $`G`$ maps it to a
variate $`z = G^{-1}(p)`$: the standard Normal, the standard Gumbel $`G(z) = \exp(-e^{-z})`$, the standard Uniform
($`z = p`$), or log10-uniform ($`z = \log_{10}(p + c)`$, $`c = 1`$ only when $`p_{\min} = 0`$, which the validation
excludes, so $`c = 0`$).

**Bins.** The variate range is cut into $`K`$ bins of equal width $`\delta = (z_{\max} - z_{\min}) / K`$, the edges
accumulated as $`z_{j+1} = z_j + \delta`$ from $`z_0 = z_{\min}`$, with probability edges $`p_j = G(z_j)`$. The bins
are exhaustive: the first bin carries all the mass below its upper edge and the last all the mass above its
lower edge,

```math
\pi_0 = p_1, \qquad \pi_j = p_{j+1} - p_j \ (0 < j < K - 1), \qquad \pi_{K-1} = 1 - p_{K-1}, \qquad (1)
```

so the masses telescope to 1.

**Within-bin rules.** Bin $`j`$ holds $`M`$ events with uniforms $`u_1, \dots, u_M`$. With the bin's variate bounds
$`v_l = G^{-1}(p_j)`$ and $`v_u = G^{-1}(p_{j+1})`$:

| Rule | Probability $`p_i`$ | Weight $`w_i`$ |
|---|---|---|
| `uniform_in_variate` (read from a dictionary without a rule) | $`G(v_l + u_i (v_u - v_l))`$ | $`\pi_j / M`$ |
| `uniform_in_probability` | $`p_j + u_i (p_{j+1} - p_j)`$ | $`\pi_j / M`$ |
| `midpoint` | $`(p_j + p_{j+1}) / 2`$ | $`\pi_j / M`$ |
| `importance_weighted` | $`G(z_i)`$, $`z_i = v_l + u_i (v_u - v_l)`$ | $`\pi_j \, g(z_i) / \sum_{k=1}^{M} g(z_k)`$, $`g = dG/dz`$ |
| `stratified_in_probability` (default) | $`p_j + ((i - 1 + u_i) / M) (p_{j+1} - p_j)`$ | $`\pi_j / M`$ |
| `importance_unbiased` | $`G(z_i)`$, $`z_i = v_l + u_i (v_u - v_l)`$ | $`g(z_i) (v_u - v_l) / M \cdot \pi_j / (p_{j+1} - p_j)`$ |

For the log10-uniform scale $`g(z) = \ln(10)\,(p + c)`$; for the Uniform scale $`g \equiv 1`$.

**The estimate inside a bin.** Read through the stratified estimator of [Frequency
estimators](estimators.md), bin $`j`$ contributes $`\hat S_j(x) = \sum_i w_i \mathbf 1(p_i \gt p_x)`$ to the
exceedance of a level $`x`$ with $`p_x = F(x)`$ (for a response monotone in the magnitude). For $`p_j \lt p_x \lt p_{j+1}`$
in an inner bin, the true contribution is $`p_{j+1} - p_x`$ and the rules' expectations are

```math
\begin{aligned}
\mathbb E\,\hat S_j^{\,\text{prob}} &= \pi_j \,\frac{p_{j+1} - p_x}{p_{j+1} - p_j} = p_{j+1} - p_x,
\\ \mathbb E\,\hat S_j^{\,\text{var}} &= \pi_j \,\frac{v_u - G^{-1}(p_x)}{v_u - v_l},
\\ \hat S_j^{\,\text{mid}} &= \pi_j \,\mathbf 1\big((p_j + p_{j+1})/2 > p_x\big),
\\ \hat S_j^{\,\text{iw}} &= \pi_j \,\frac{\sum_i g(z_i)\,\mathbf 1(z_i > G^{-1}(p_x))}{\sum_i g(z_i)}
\ \to\ p_{j+1} - p_x \quad \text{as } M \to \infty.
\end{aligned} \qquad (2)
```

`uniform_in_probability` and `stratified_in_probability` (the default) are unbiased; `importance_weighted` is a self-normalized ratio estimator, consistent
with an $`O(1/M)`$ bias; `uniform_in_variate` and `midpoint` are **quadrature rules**: their expectations are exact
at the bin edges and depart from the truth between them, the departure shrinking roughly with the square of the
bin width (the interpolation in $`z`$ instead of $`p`$, and the step function). At the screening configuration
(20 Gumbel bins over 0.99 to 1e-8) the largest relative departure of the expected exceedance between inner bin
edges is about 13 % for `uniform_in_variate` and about 46 % for `midpoint`, both in the rarest inner bin; in
level space the error is much smaller.

**The end bins.** The exhaustive masses (1) put the mass outside $`[p_{\min}, p_{\max}]`$ on draws inside it. At a
level inside the first or last bin even the unbiased rule reads
$`\pi_0 (p_1 - p_x)/(p_1 - p_{\min}) + (1 - p_1)`$ and $`\pi_{K-1} (p_{\max} - p_x)/(p_{\max} - p_{K-1})`$
respectively, not $`1 - p_x`$. At the screening configuration the first bin reads AEP 1 at 0.99 (+1 %) and the
last bin reads 0 at 1e-8 and 27 % low at its midpoint. Under every rule the curve is exact in expectation at
the inner bin edges $`p_1, \dots, p_{K-1}`$; between them only the unbiased rules are, and reads inside the end bins carry
this error under every rule. Choose the range wider
than the AEPs to be reported, or set the tail bin below.

**The tail bin.** With `tail_bin` set, the last bin is drawn over its full mass instead of inside its bounds:

```math
p_i = \min\big(p_{K-1} + u_i (1 - p_{K-1}),\ 1 - 2^{-53}\big), \qquad w_i = \pi_{K-1} / M, \qquad (3)
```

under every within-bin rule (the importance-weighted densities of the bin are all one). The bins and their masses
are unchanged, so a holder binds the same stratification. At a level whose AEP $`a`$ lies in the tail bin,
$`a \lt 1 - p_{K-1}`$, the read is $`\pi_{K-1} B / M`$ with $`B \sim \text{Binomial}(M, q)`$ and $`q = a / (1 - p_{K-1})`$:
unbiased, with relative standard deviation $`\sqrt{(1 - q)/(q M)}`$, and exact with zero variance at the inner
edge $`a = 1 - p_{K-1}`$. The interior bins keep their rule.

`MagnitudeStratification.with_tail_bin(inner_min_aep, max_aep, K, scale, rule)` places the inner edge at
`inner_min_aep`: it extends `min_aep` by one bin width on the importance variate,
$`\text{min\_aep} = 1 - G\big(G^{-1}(1 - \text{inner\_min\_aep}) + \delta\big)`$ with
$`\delta = \big(G^{-1}(1 - \text{inner\_min\_aep}) - G^{-1}(1 - \text{max\_aep})\big)/(K - 1)`$, so $`K - 1`$ interior
bins tile $`[\text{inner\_min\_aep}, \text{max\_aep}]`$ and the event count stays $`K M`$. The inner edge holds
`inner_min_aep` to the rounding of the variate round trip (about $`10^{-9}`$ relative). At the screening
configuration (20 Gumbel bins, interior range 0.99 to 1e-8, 50 events per bin) `min_aep` becomes
3.4997715836e-9 and:

| Read | Bounded last bin (`tail_bin` off) | Tail bin, 19 + 1 bins |
|---|---|---|
| AEP 2e-8 (relative bias / SD) | -20.8 % / 9.4 % | 0 / 6.5 % |
| AEP 1e-8 | -100 % / 0 | 0 / 0 (inner edge) |
| AEP 5e-9 | -100 % / 0 | 0 / 14.1 % |
| AEP 1e-9 | -100 % / 0 | 0 / 42.4 % |
| AEP 1e-10 | -100 % / 0 | 0 / 141 % |
| RMS relative SD of the interior reads, AEP 1e-7 to 1e-2 (`uniform_in_probability`) | 5.93 % | 6.23 % |
| Largest interior `uniform_in_variate` quadrature error | 13.05 % | 14.5 % |

The first bin is left as it is: its bias is at most the mass outside the range relative to the exceedance there
(+1.01 % at AEP 0.99). A tabulated curve holds its last node beyond its table, so the generators refuse a tail bin
with one (`stochastics.apply.frequency.check_tail_bin_support`).

**Composed with pattern ratios.** The parametric storm-transposition design's parent strata draw a magnitude by these
rules and a pattern conditional on it; under a pattern-depth tilt each row's weight is the rule's weight times the
pattern's likelihood ratio, never renormalized within the bin. The magnitude part keeps the rule's properties above
(unbiased, quadrature or self-normalized); the pattern part has expectation one and adds no bias, only variance, which
the stratum's sample variance carries (`StratifiedAnnual(weighted_errors=True)`;
[Parametric storm transposition](parametric-sst.md#the-annual-strata-layout)).

**Skips.** With `skip_event_aep` set, an event with $`1 - p_i \gt \text{skip\_event\_aep}`$ is not routed and keeps its
weight as non-exceeding mass, which adds no error at levels whose events cannot come from such frequent magnitudes.

### Precision reporting

Read without an annualizing rate (the rainfall- and volume-frequency designs), the stratified estimate of the annual exceedance at a level $`x`$ and its binomial variance are

```math
\hat P(x) = \sum_j \pi_j \hat p_j(x), \qquad
\widehat{\mathop{\mathrm{Var}}}\,\hat P(x) = \sum_j \pi_j^2 \frac{\hat p_j (1 - \hat p_j)}{M_j - 1}, \qquad (4)
```

with $`\hat p_j`$ the weighted share of bin $`j`$'s $`M_j`$ events exceeding $`x`$ (Cochran 1977, section 5.3). The
post-processor reports the simulation effective years

```math
n_{\text{eff}}(x) = \frac{\hat P (1 - \hat P)}{\widehat{\mathop{\mathrm{Var}}}\,\hat P}, \qquad (5)
```

the number of plain Monte Carlo years whose binomial error equals the stratified one (`ess_annual` of the results,
`stochastics.postprocess.measures.simulation_effective_years`); it is undefined where $`\hat P`$ is 0 or 1 or the
variance is zero. A tail bin of mass $`\pi_j`$ with $`M_j`$ events reached by a rare level contributes
$`\pi_j^2 \hat p_j (1 - \hat p_j)/(M_j - 1)`$, so $`n_{\text{eff}}`$ far exceeds the event count at rare AEPs, which
is the gain of stratification over plain sampling. It describes the simulation's precision only: it is not
catalog information and not an equivalent record length. The weight health of each bin (the Kish size of its
relative weights, the largest weight share) is the sampling-diagnostics product
(`stochastics.postprocess.diagnostics.sampling_diagnostics`), one row per bin and one for the run.

## Numerical implementation

- The bins are one Numerics `Stratify.Probabilities` call (exhaustive); the variate bounds are one
  `InverseCDF(IList)` call over the bin edges; a bin's draws are one `CDF(IList)` call (and one `PDF(IList)` call
  for the densities), evaluated element by element in draw order, so probabilities and weights are bit-identical on the same platform.
- `importance_weighted` sums the densities in draw order and multiplies each by $`\pi_j / \sum g`$.
- `variate_densities` returns the unnormalized densities $`g(z_i)`$ of the caller's uniforms, element by element, the
  values `importance_weighted` normalizes.

## Parameters

| Argument | Meaning | Range | Default |
|---|---|---|---|
| `min_aep` | rarest AEP of the range | (0, 1), below `max_aep` | 1e-8 |
| `max_aep` | most frequent AEP of the range | (0, 1) | 0.99 |
| `number_of_bins` ($`K`$) | bins | $`\ge 2`$ | 20 |
| `scale` ($`G`$) | `normal`, `gumbel`, `uniform`, `log10_uniform` | | `normal` |
| `rule` | within-bin rule | the six tokens above (the last two have no `WithinBinRule` code) | `stratified_in_probability` |
| `skip_event_aep` | frequent-event skip | NaN or (0, 1) | NaN (off) |
| `tail_bin` | draw the last bin over its full mass, eq. (3) | bool | False |

All quantities are dimensionless probabilities.

## Assumptions and limitations

- The quadrature rules (`uniform_in_variate`, `midpoint`) estimate their own quadrature expectation, not the
  parent law within a bin; they are kept for reproducing established studies and the screening preset.
  Use `stratified_in_probability` (the default), `uniform_in_probability` or `importance_weighted` (consistent, with an $`O(1/M)`$ bias) when the curve is read between bin edges.
- The end-bin error above applies to every rule unless the tail bin is set; the tail bin corrects the rare end
  only (the frequent end's error is at most the mass beyond `max_aep` relative to the exceedance there).
- The tail bin needs a frequency curve defined to AEP 0 (a parametric curve); the parent strata of the parametric
  storm-transposition design do not support it, because their products identify the stratification by its XML
  element, which carries no tail-bin attribute.
- The stratification is one-dimensional: it stratifies the magnitude only, not the pattern or the season.

## Validation

| Evidence | Kind | Where |
|---|---|---|
| The tail bin: the exact expectation and standard deviation of the reads at the screening configuration (unbiased through the tail, zero variance at the inner edge, the relative SDs above), and a 300-replication pass through the assembler within five standard errors of them | numerical verification | `tests/sampling/test_tail_bin.py` |
| Simulation effective years (5) and the per-bin diagnostics on hand-computed two-bin layouts (7 and 12 years; Kish sizes 3, 4 and 6.25), every other results column unchanged, and a Mode 2 recipe's curve against $`\hat P(1 - \hat P)/\mathrm{SE}^2`$ | closed form | `tests/postprocess/test_postprocess_stratified_precision.py` |
| Tail-bin recipes: only the last bin's draws change, strata and every other bin are bit-identical to the same stratification without the flag, recipes without the flag keep their pinned identities, tabulated curves and the parent strata are refused | regression | `tests/recipe/test_tail_bin_recipes.py` |
| The four rules against plain Monte Carlo on a Gumbel(30, 8) magnitude at the screening configuration: the unbiased rules within five standard errors of the truth; the quadrature rules equal to their own quadrature expectation, which departs from the truth between edges | numerical verification | [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md), `tests/sampling/test_stratify_against_plain_monte_carlo.py` |

**Scientific validation is unqualified** (the method is a sampling scheme; its use on a basin inherits the
assumptions of the generator that uses it).

## References

- Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley (stratified estimation).
- Owen, A. B. (2013). *Monte Carlo Theory, Methods and Examples* (self-normalized importance sampling).
- Smith, C. H. (2018). A robust and efficient stochastic simulation framework for estimating reservoir
  stage-frequency curves with uncertainty bounds. ANCOLD.
