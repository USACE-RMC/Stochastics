# Technical reference

The technical reference states the mathematics behind each sampling decision the package makes: what is drawn,
from which law, with which weight, and how the weighted events integrate into a frequency curve. The
[guides](../guides/stochastic-workflow.md) show how to run each method; the API reference documents every
function and contract. Each method page has the same sections:

1. **Mathematical formulation**: the equations, numbered, in the notation below.
2. **Numerical implementation**: the order of operations, the streams, the reductions and the edge cases that
   decide the bits.
3. **Parameters**: symbols, meanings, valid ranges and units in both unit systems.
4. **Assumptions and limitations**: what the method does not do, and what it refuses.
5. **Validation**: the tests that check the implementation, labelled by kind (below).
6. **References**: the primary literature.

## Kinds of evidence

The validation sections label every piece of evidence by what it shows. The labels are not interchangeable.

| Kind | What it shows | What it does not show |
|---|---|---|
| **Numerical verification** (closed forms, independent implementations, known-truth Monte Carlo) | The estimator recovers a known answer on a synthetic problem within its standard errors, or agrees with an independently written solver. [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) is the main record for the sampling designs. | That the model describes any real basin. |
| **Regression** (unit tests, pinned identities) | The behaviour, refusals and byte layouts do not change unnoticed. | Correctness against an external reference. |
| **Scientific validation** | That the method, with its assumptions, reproduces observed flood or rainfall frequency at real sites. | Not available: **scientific validation is unqualified for every method in this reference.** No page claims it. |



## Notation

| Symbol | Meaning |
|---|---|
| $`p`$ | Non-exceedance probability of a magnitude, $`p = F(x)`$; the annual exceedance probability is $`1 - p`$ |
| $`F`$, $`F^{-1}`$ | The frequency curve's CDF and inverse CDF (an RMC.Numerics distribution or table) |
| $`K`$, $`j`$ | Number of strata (bins), stratum index $`j = 0, \dots, K-1`$ |
| $`M_j`$ or $`E_s`$ | Events drawn in stratum $`j`$ (the quota) |
| $`\pi_j`$ | Probability mass of stratum $`j`$; $`\sum_j \pi_j = 1`$ |
| $`w_e`$ | Weight of event $`e`$; a probability mass |
| $`v_e`$ | Routed response of event $`e`$ (a flow, stage or depth) |
| $`\mathbf 1(\cdot)`$ | Indicator |
| $`\Delta t`$ | Model time step, hours |
| $`D_c`$ | Critical duration, hours; $`K_c = D_c / \Delta t`$ steps |
| $`\lambda`$ | Pattern scale factor (Mode 1 and Mode 2), dimensionless |
| $`\Lambda`$ | Arrival rate of storms or events, per year |
| $`u, v, w`$ | Uniforms on $`[0, 1)`$ from named Mersenne Twister streams |

Units follow the declared unit system: US customary (in, cfs, acre-ft, mi²) or metric (mm, m³/s, m³, km²).
Times are hours, and dates are .NET ticks (100 ns since 0001-01-01) so that every calendar decision is exact. Weights and probabilities are dimensionless.

## Streams and seeds

Every random decision is the inversion of uniforms drawn from a named stream:
$`\text{stream seed} = \mathop{\mathrm{derive\_seed}}(\text{master seed}, \text{name})`$, an FNV-1a funnel over the
name, then a Mersenne Twister (`stochastics.random`). A full-uncertainty run seeds one generator per
realization from the stream's seed vector. A cloud-compute run is the same run, decided once by its planner at one
master seed and sliced for its event jobs. The registered names are listed in `stochastics.streams`; [Seeds and content
identities](../reference/seeds-and-identities.md) documents the functions, and
[Determinism](../determinism.md) records the reduction order of every scalar.

Because each decision has its own stream and every event draws whether or not it is routed, changing one
decision (a skipped event, a new secondary source) never shifts the draws of another.

## Pages

| Page | Covers |
|---|---|
| [Magnitude stratification](magnitude-stratification.md) | Bins on an importance variate, the six within-bin rules and their quadrature error |
| [Rainfall-frequency recipes (Mode 2)](rainfall-frequency.md) | Magnitude, areal reduction, seasonality, pattern pick, scale factor in both scaling modes, knowledge uncertainty |
| [Volume-frequency recipes (Mode 1)](volume-frequency.md) | Flow or volume magnitude, target mean flow, hydrograph scaling |
| [Storm-transposition designs](sst-designs.md) | The nominal storm-placement measure, the fixed-quota designs, the parametric design and the IID event samplers |
| [Credible range of storm transposition](credible-range.md) | The point and geometry ceilings, the Beta(1, n) ceiling law, the overlap diagnostic, the flat-tail onset, the sampling-requirement ladder and the record-improvement predictor |
| [Parametric storm transposition](parametric-sst.md) | Annual, generic and Poisson–GPD parents, the annual-strata and Poisson-year generators, their weights and what "exact" means for each |
| [kNN pattern pairing](knn-pattern-pairing.md) | The donor set of a magnitude, the pattern law, the tilts inside it and rank-band pairing |
| [Parent-bin proposal](parent-bin-proposal.md) | An IID proposal over the parent bins of Poisson-year parametric SST and its likelihood ratios |
| [Water-year cell estimator](water-year-cells.md) | Enumerated water years, the self-normalized and ordinary within-cell estimators, the plug-in correction, grouped pseudo-years |
| [Sampling diagnostics](sampling-diagnostics.md) | The Kish sizes, weight shares and warnings of a run, and the simulation effective years |
| [Within-bin precision](within-bin-precision.md) | The study of the within-bin rules' bias and spread and the default it sets |
| [References](references.md) | Every work these pages cite |
| [Site-mixture importance sampling](site-mixture.md) | A defensive mixture of band-stratified severity axes that equalizes precision across sites; the nonparametric design, the parametric kNN tilt and the routing view |
| [Frequency estimators](estimators.md) | The stratified estimator, ordinary and self-normalized importance sampling, the Kish effective sample size, Poisson annualization |
| [Date-index chains](date-index-chains.md) | Season pools, block, stationary and nearest-neighbour chains, record variants |
| [Secondary sources](secondary-sources.md) | Copula-linked magnitudes and seasonal resampled sources |
| [Determinism](../determinism.md) | Reduction orders and cross-platform rules |
| [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) | The known-truth verification of every design |
