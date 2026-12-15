# Importance sampling against plain Monte Carlo

This page retains synthetic regression and consistency results comparing sampling designs with plain Monte
Carlo and their stated targets. Some targets use production enumeration, production distributions, or equations
implemented within the same test suite. Those comparisons do not independently verify numerical correctness.
The historical `truth` labels below name the target used by each experiment; they do not certify an external
reference. The results also include biased quadrature rules, whose limitations must remain visible.

Independent numerical acceptance needs a published reference, a trusted external package with documented
conventions, or a predeclared recovery experiment against a known parent generated independently of the
production path. See [Numerical qualification](../guides/numerical-qualification.md). Repeated replications
can assess consistency and Monte Carlo spread, but do not establish coverage of uncertainty intervals or
scientific applicability to a real basin. Those claims remain separately qualified.

## Method

Each problem fixes a model, a set of test levels and plain Monte Carlo at the same event budget, and is repeated
over independent replications (fixed seeds). With `K_SE = 5` declared before any draw, the suite asserts at every
level:

1. `|mean_design - truth| <= K_SE * se(mean_design)`, the standard error of the mean being the
   between-replication standard deviation over the square root of the replication count;
2. `|mean_design - mean_plain| <= K_SE * sqrt(se(mean_design)^2 + se(mean_plain)^2)`;
3. the mean reported variance over the between-replication variance lies in `[1/3, 3]` (where the estimator
   reports a standard error);
4. the plain-to-design variance ratio at the same budget is at least a declared factor at the tail levels, for
   the designs that target the tail.

The weights, standard errors, Kish effective sample sizes and plotting positions are the package's own
(`stochastics.postprocess.measures`, `stochastics.postprocess.errors`, `stochastics.sampling.annual`); the tests
add no estimator of their own.

| Problem | Truth | Plain Monte Carlo | Designs |
|---|---|---|---|
| Nonparametric SST (`tests/transposition/test_designs_against_plain_monte_carlo.py`): 16 Gaussian storm cells with exposure windows of 20, 40 and 80 years on a 14 x 14 grid over a four-cell watershed | exact enumeration of every storm-placement pair, `TranspositionEnumeration.exceedance_masses` | `UniformTranspositionDesign(1)` with exposure-weighted storms | `UniformTranspositionDesign(4)` (depth-rank strata), `EnumeratedDepthDesign(5, 0.5, 2e-3)` (pair strata); read by `StratifiedAnnual` |
| Parametric SST (`tests/sampling/test_samplers_against_plain_monte_carlo.py`): 12 storms on a 10 x 10 grid, a POT GPD event parent (threshold 10 mm, scale 8 mm, shape 0.1) aligned in three bands, response = magnitude times a fixed per-pattern factor in [0.6, 1.4] | the finite sum over bands and pairs of the parent survival (module docstring), `1 - exp(-lambda S)` for years | the nominal aligned sampler (unit likelihood ratios) | IID band proposals; IID parent-bin proposals at pattern exponents 0 and 1; fixed-quota parent strata under all four within-bin rules at both exponents; the driver's fixed-quota band design (`ParametricTranspositionDesign`); Poisson years under `PoissonEvents` ordinary and self-normalized |
| Mode 2 magnitude (`tests/sampling/test_stratify_against_plain_monte_carlo.py`): a Gumbel(30, 8) annual magnitude, the screening stratification (20 Gumbel bins, 0.99 to 1e-8, 50 events per bin) | `1 - F(x)` | equal-weight uniform draws; its variance `S (1 - S) / n` exactly | the four within-bin rules, read by `StratifiedAnnual` |

## Results

`verification/python/is_vs_plain_monte_carlo.py` reruns the three problems with more replications (400 for the
nonparametric problem, 200 for the parametric one, 1,000 for the magnitude rules) and writes the receipt
`verification/python/receipts/is_vs_plain_monte_carlo.json`: per estimator and level the truth, the mean, the
deviations in standard errors, the variance ratio, the reported-to-observed variance ratio and the Kish effective
sample sizes of the exceeding events (`ESS (event)`) and of the exceeding years (`ESS (year)`). The summary below
gives, per estimator, the largest deviations over the levels and the values at the rarest level.

| Problem | Estimator | max abs z (truth) | max abs z (plain) | Rarest truth | Mean / truth - 1 there | Var ratio there | Reported / observed var (range) | ESS there (event / year) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nonparametric SST | plain (uniform, 1 stratum) | 1.00 | 0.00 | 0.00128 | +0.011 | 1 | 0.90 to 1.04 | 3 |
| nonparametric SST | uniform-4 | 1.63 | 1.57 | 0.00128 | +0.039 | 0.759 | 0.87 to 1.01 | 2 |
| nonparametric SST | enumerated-5 | 1.94 | 1.33 | 0.00128 | +0.001 | 349 | 0.89 to 1.13 | 267 |
| parametric SST, events | plain (nominal bands) | 0.63 | 0.00 | 0.0018 | -0.022 | 1 | 0.93 to 1.02 | 4 |
| parametric SST, events | IID band proposal, ordinary | 1.06 | 0.65 | 0.0018 | +0.001 | 31.6 | 0.92 to 1.20 | 133 |
| parametric SST, events | IID band proposal, self-normalized | 1.60 | 0.74 | 0.0018 | +0.004 | 25.9 | 0.90 to 1.22 | 133 |
| parametric SST, events | IID parent bins, exponent 0, ordinary | 2.19 | 1.02 | 0.0018 | -0.029 | 6.24 | 0.92 to 1.22 | 25 |
| parametric SST, events | IID parent bins, exponent 0, self-normalized | 2.19 | 1.03 | 0.0018 | -0.029 | 6.1 | 0.92 to 1.21 | 25 |
| parametric SST, events | IID parent bins, exponent 1, ordinary | 1.60 | 0.73 | 0.0018 | -0.020 | 7.53 | 0.99 to 1.24 | 25 |
| parametric SST, events | IID parent bins, exponent 1, self-normalized | 1.57 | 0.75 | 0.0018 | -0.020 | 7.09 | 0.95 to 1.21 | 25 |
| parametric SST, events | fixed-quota parent strata, uniform_in_probability, exponent 0 | 2.65 | 0.74 | 0.0018 | -0.014 | 18.4 |  | 70 |
| parametric SST, events | fixed-quota parent strata, uniform_in_probability, exponent 1 | 1.72 | 0.57 | 0.0018 | -0.011 | 18.7 |  | 71 |
| parametric SST, events | fixed-quota parent strata, importance_weighted, exponent 0 | 2.56 | 0.60 | 0.0018 | -0.012 | 51.9 |  | 130 |
| parametric SST, events | fixed-quota parent strata, importance_weighted, exponent 1 | 2.04 | 0.42 | 0.0018 | -0.011 | 39.2 |  | 132 |
| parametric SST, events | fixed-quota parent strata, midpoint, exponent 0 | 325.52 | 48.28 | 0.0018 | -0.499 | 498 |  | 209 |
| parametric SST, events | fixed-quota parent strata, midpoint, exponent 1 | 300.52 | 45.61 | 0.0018 | -0.500 | 424 |  | 208 |
| parametric SST, events | fixed-quota parent strata, uniform_in_variate, exponent 0 | 81.80 | 25.14 | 0.0018 | +0.711 | 11.6 |  | 87 |
| parametric SST, events | fixed-quota parent strata, uniform_in_variate, exponent 1 | 77.05 | 25.56 | 0.0018 | +0.718 | 8.66 |  | 89 |
| parametric SST, events | fixed-quota band design | 1.71 | 0.79 | 0.0018 | +0.006 | 43 | 0.93 to 1.22 | 148 |
| parametric SST, Poisson years | plain (nominal bands) | 1.57 | 0.00 | 0.00537 | +0.025 | 1 | 0.89 to 1.00 | year 22 |
| parametric SST, Poisson years | IID band proposal, ordinary | 1.44 | 1.05 | 0.00537 | +0.018 | 1.6 | 0.91 to 1.08 | year 54 |
| parametric SST, Poisson years | IID band proposal, self-normalized | 2.46 | 1.71 | 0.00537 | +0.033 | 1.36 | 0.78 to 1.05 | year 54 |
| Mode 2 magnitude | uniform_in_probability | 0.58 |  | 5e-07 | +0.000 | 2.03e+06 | 0.92 to 1.13 |  |
| Mode 2 magnitude | importance_weighted | 2.77 |  | 5e-07 | +0.001 | 1.42e+06 | 0.68 to 1.49 |  |
| Mode 2 magnitude | uniform_in_variate | 56.25 |  | 5e-07 | +0.027 | 2.96e+06 | 0.95 to 1.07 |  |
| Mode 2 magnitude | midpoint | deterministic |  | 5e-07 | +0.081 |  |  |  |

For the two quadrature rules the variance ratio compares the spread of a biased estimate and is not a measure of efficiency; `deterministic` marks a rule with no Monte Carlo spread.

Reading the table:

- Every design whose draws follow the target law agrees with the truth and with plain Monte Carlo within five
  standard errors, under both the ordinary and the self-normalized estimator.
- The enumerated-depth design reduces the variance by factors of 7 to 350 at exceedances of 0.03 and below; the
  depth-rank strata of `UniformTranspositionDesign(K)` do not (they stratify by the storms' catalog depth, not the
  basin response, and draw equal counts per stratum), and give no variance reduction on this problem.
- The IID proposals and the fixed-quota parent strata reduce the event variance in the tail by factors of 6 to
  50. Read as Poisson years, the same band proposal gives annual weights of large variance (a year's ratio is the
  product of its events' ratios): the variance ratio falls below 1 at common levels and stays near 1 to 2 in the
  tail, and at common levels the year effective sample size is a tenth of the plain one. Choose a proposal for the quantity that
  is read.
- The self-normalized Poisson-year estimate sits 1 to 3 % above the truth at 4,000 years (within its standard
  errors): the ratio estimator's `O(1/N)` bias, which the ordinary estimator does not have.
- `midpoint` and `uniform_in_variate` are quadrature rules, not samplers of the parent law within a bin. Their
  estimate is exactly their own quadrature expectation (asserted), and that expectation departs from the truth
  at a level inside a bin: at the screening configuration by 3 to 12 % for `uniform_in_variate` and up to 42 %
  for the midpoint step function; with the parametric problem's 8 coarse parent bins, by up to 72 % and 50 %.
  The departure is exact at a bin edge and shrinks as the bins narrow (asserted). `uniform_in_probability` and
  `importance_weighted` carry no such error.

## Mode 2 recipes recover their inputs

`tests/recipe/test_rainfall_recovery.py` reads the decisions of `generate_rainfall_frequency` back and checks
that they reproduce the inputs that made them. The problem: a GEV point-depth curve (location 2.0 in, scale
0.6 in, shape -0.1 in the Numerics convention) over a six-hour critical duration, a fixed areal-reduction factor
of 0.85, the screening stratification (20 Gumbel bins, 0.99 to 1e-8), twelve month weights with none in
November, and four two-subbasin storm patterns on a 24-step hourly window with selection weights 1, 2, 3 and 0.5
and different month eligibilities. The declared constants are `K_SE = 5`, the reported-to-observed variance band
`[1/3, 3]`, a family-wise chi-squared false-alarm probability of `1e-3` split over the module's twelve tests, and
a round-off allowance of `1e-12` relative for the materialized depths.

| Input | How it is read back | Assertion |
|---|---|---|
| The magnitude law | 200 recipes (master seeds `20261024 + r`); the response of each event is its target depth, read by `EventTable.from_recipe` and `assemble` with `StratifiedAnnual` at the six levels `0.85 x_p` for AEPs 0.05 to 5e-7 inside bins | `uniform_in_probability` and `importance_weighted`: mean = `S(x / 0.85)` within `K_SE` standard errors of the mean; `uniform_in_probability`: reported variance within the band |
| The seasonality | the month column of a 10,000-event recipe | zero-weight months never drawn; Pearson's statistic below the chi-squared quantile |
| The pattern selection | the pattern column of the same recipe, per drawn month | ineligible patterns never drawn; per month, Pearson's statistic against the normalized weights of the eligible patterns below its quantile |
| Stream separation | the month, pattern and start columns under the four rules at one seed | bit-identical |
| The areal reduction | a point curve with the fixed factor against the same curve read as basin average, at one seed; a duration curve | probabilities, magnitudes, weights, months and patterns bit-identical; `areal_factor` is the factor (the duration curve's at the critical duration); `target = magnitude * areal_factor` bit for bit |
| The scaling | every routed event, both scaling modes | `scale_factor = target / peak_value` bit for bit; the materialized event is the prepared pattern times the factor (whole pattern, or the peak window with the rest untouched) bit for bit; its basin-average depth over the peak window is the target within `1e-12` relative |

The two quadrature rules are checked against their documented behaviour, not for unbiasedness:
`uniform_in_variate` equals its exact quadrature expectation within `K_SE` standard errors and lies above the
truth by more than the replications resolve (+3 to +12 % at the six levels); `midpoint` places every event at its
bin's midpoint (the magnitudes do not change with the seed) and reads exactly the sum of the masses of the bins
whose midpoint lies above the level (-42 to +16 % against the truth at these levels).

Over the declared seed and five alternative seeds, the largest deviation was 2.3 standard errors for the two
unbiased rules (relative departures of the mean below 1.2 %), the reported-to-observed variance ratio of
`uniform_in_probability` lay in 0.89 to 1.23 (0.64 to 1.61 for `importance_weighted`, whose binomial form is
approximate and is not asserted), the month statistic was at most half its quantile and every pattern statistic
under 0.41 of its quantile. The module runs in about 15 seconds. This module is the generator's own
statistical evidence, on a synthetic problem, and is not a validation of any rainfall-frequency study.

## The tail bin

`tests/sampling/test_tail_bin.py` checks the last bin drawn over its full mass (`tail_bin`, built with
`MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", ...)`: 19 interior bins tiling AEP 0.99 to 1e-8
and the tail bin beyond, 50 events per bin, 1,000 events). For a response monotone in the magnitude the read at
AEP `a` in bin `j` is `sum_{k>j} pi_k + pi_j B / M` with `B` binomial, so its exact mean and standard deviation are
closed forms. The test asserts the closed forms (unbiased at every AEP from 0.5 to 1e-12, zero variance at the
inner edge) and runs 300 replications through `TotalProbabilityAssembler`: at AEPs 1e-2, 1e-6, 2e-8, 8e-9, 5e-9,
2e-9 and 1e-9 the mean lies within `K_SE = 5` standard errors of the exact mean and the observed variance within
`[1/3, 3]` of the exact variance (eight alternative seeds: no failure).

| AEP | Bounded last bin: bias / SD | Tail bin: bias / SD |
|---|---|---|
| 2e-8 | -20.8 % / 9.4 % | 0 / 6.5 % |
| 1e-8 | -100 % / 0 | 0 / 0 |
| 5e-9 | -100 % / 0 | 0 / 14.1 % |
| 2e-9 | -100 % / 0 | 0 / 28.3 % |
| 1e-9 | -100 % / 0 | 0 / 42.4 % |
| 1e-10 | -100 % / 0 | 0 / 141 % |

The interior pays one bin width: the RMS relative SD of the `uniform_in_probability` reads between AEPs 1e-7 and
1e-2 grows from 5.93 % to 6.23 % and the largest interior `uniform_in_variate` quadrature error from 13.05 % to
14.5 %. On a Gumbel(30, 8) magnitude (Monte Carlo, 1,000 replications, levels read by the assembler's Normal-Z
inversion) the level at AEP 1e-8 is read +0.17 high with SD 0.17 (bounded: -3.82, SD 0.57) and at 1e-9 +0.88 with
SD 3.55 (bounded: -18.9, the largest event, SD 0.31); below about 1e-10 the 50 tail events rarely reach, and the
level read clamps.

## Kish effective sample size

`ESS = (sum w)^2 / sum w^2` over the units exceeding the level: events for the event estimators and the
stratified measure, synthetic years for `PoissonEvents`. Under plain Monte Carlo it is the count of exceeding
units. The annual effective sample size (`ess_annual` of the results contract) is defined for the
water-year cell measure ([technical reference](../technical-reference/water-year-cells.md)) and the stratified
measure read without an annualizing rate
([magnitude stratification](../technical-reference/magnitude-stratification.md#precision-reporting)); the per-year figures above are those of the Poisson-year reads.

## Reproducing

```text
python verification/python/is_vs_plain_monte_carlo.py --output receipt.json
```

The script imports the suite modules, so it runs the code the suite runs. It took 80 seconds on a
22-thread Windows workstation.
