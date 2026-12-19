# Importance sampling against plain Monte Carlo

**With 2,400 storms, band importance sampling reduced the run-to-run spread by 82%
at the rarest tested event response.** In this synthetic example of parametric stochastic storm
transposition (SST), the chance of exceeding 89.6 mm is **0.1795% per storm**. Across 200
runs, the middle 80% of estimates ranged from **0.083% to 0.292%** with plain Monte
Carlo (MC) and from **0.159% to 0.200%** with importance sampling (IS).

Plain MC draws storms in their usual proportions. Band IS draws more storms from the two
most severe bands and weights each by its target probability divided by its sampling
probability. At the rarest threshold, a plain run averaged only **4.2 exceedances**.
The weighted estimate had the equivalent of **133 equally weighted exceedances** by
the [Kish measure](#kish-effective-sample-size).

## Event frequency at the same storm budget

![Event frequency curves with a narrow IS range at high responses and a wide plain MC range.](is-events.png)

Read across at a fixed response. The dashed curve is the model target. Circles and
diamonds show the means of the 200 runs. All three nearly coincide. The shaded ranges
connect the 10th and 90th percentiles at each of the five tested responses. A narrower range means
more repeatable estimates. The ranges describe variation from **one run to the next**.
They do not measure uncertainty about the underlying rainfall model.

**Spread** is the standard deviation across runs divided by the target probability.
Smaller is better. **Variance gain** is plain MC variance divided by IS variance.
Above 1× favors IS. Below 1× favors plain MC.

<!-- begin events -->

| Response (mm) | Target | MC spread | IS spread | Change in spread | Variance gain |
|---:|---:|---:|---:|---:|---:|
| 30.7 | 10.8069% | 6.0% | 5.1% | 16% less | 1.42× |
| 43.6 | 3.5429% | 11.0% | 4.4% | 60% less | 6.21× |
| 56.8 | 1.4018% | 17.0% | 6.4% | 62% less | 6.93× |
| 73.0 | 0.5077% | 29.0% | 6.4% | 78% less | 20.6× |
| 89.6 | 0.1795% | 48.4% | 8.6% | 82% less | 31.6× |

<!-- end events -->

At 89.6 mm the standard deviation fell from 0.0869 to 0.0155 percentage points.
The **31.6× variance gain** corresponds to a factor of $`\sqrt{31.6} \approx 5.6`$
in standard deviation. Projecting from the observed MC variance, plain MC would need
roughly **76,000 independent storm draws** ($`2{,}400 \times 31.6`$) to match that
precision at this threshold. This projection uses inverse sample-size scaling.
It does not measure wall-clock savings.

## Annual frequency with the same proposal

Each run now represents **4,000 synthetic years** with a Poisson mean of three storms per
year. Each year's response is its largest storm response. Both methods use the same
storm counts. The annual IS weight multiplies the likelihood ratios of every storm in
the year, including storms below the threshold.

![Annual frequency curves showing greater IS spread for common annual maxima and a modest gain at the rarest response.](is-years.png)

<!-- begin years -->

| Response (mm) | Target | MC spread | IS spread | Change in spread | Variance gain |
|---:|---:|---:|---:|---:|---:|
| 30.7 | 27.6899% | 2.6% | 11.6% | 340% more | 0.0517× |
| 43.6 | 10.0834% | 4.7% | 12.1% | 157% more | 0.152× |
| 56.8 | 4.1182% | 8.1% | 15.6% | 93% more | 0.269× |
| 73.0 | 1.5116% | 13.4% | 12.8% | 4% less | 1.08× |
| 89.6 | 0.5371% | 22.4% | 17.7% | 21% less | 1.6× |

<!-- end years -->

At 89.6 mm the variance gain drops to **1.60×**, a **21%** reduction in spread.
At 30.7 mm the annual IS estimate has **4.4 times the standard deviation** of plain
MC. Multiplying storm weights can concentrate most of the total weight in a few years.

**Choose the proposal for the quantity you will report.** Check the gain at
the annual probabilities you need before reducing a simulation budget.

## All designs at the rarest tested response

Compare rows within each table. Each group has the same budget and target. The **mean
estimate** shows agreement with the target, while **spread** measures repeatability.
The **effective hits** column reports the average effective number of exceeding
storms or years. A dash indicates a statistic the experiment did not record.

### Parametric SST events

Target **0.1795%**. Each of the 200 runs uses **2,400 storms**. The first two rows
give the comparison in the event plot.

<!-- begin event-designs -->

| Design | Mean estimate | Spread | Variance gain | Effective hits |
|---|---:|---:|---:|---:|
| Plain MC | 0.1756% | 48.4% | 1× | 4.2 |
| Band IS, ordinary | 0.1797% | 8.6% | 31.6× | 133.0 |
| Band IS, self-normalized | 0.1802% | 9.5% | 25.9× | 133.0 |
| Parent-bin IS, ordinary, exponent 0 | 0.1744% | 19.4% | 6.24× | 24.6 |
| Parent-bin IS, self-normalized, exponent 0 | 0.1743% | 19.6% | 6.1× | 24.6 |
| Parent-bin IS, ordinary, exponent 1 | 0.1759% | 17.6% | 7.53× | 25.1 |
| Parent-bin IS, self-normalized, exponent 1 | 0.1759% | 18.2% | 7.09× | 25.1 |
| Fixed quotas, uniform in probability, exponent 0 | 0.1770% | 11.3% | 18.4× | 69.8 |
| Fixed quotas, uniform in probability, exponent 1 | 0.1776% | 11.2% | 18.7× | 70.9 |
| Fixed quotas, importance weighted, exponent 0 | 0.1773% | 6.7% | 51.9× | 129.9 |
| Fixed quotas, importance weighted, exponent 1 | 0.1775% | 7.7% | 39.2× | 131.9 |
| Fixed band quotas | 0.1805% | 7.4% | 43× | 148.5 |

<!-- end event-designs -->

The ordinary estimator divides by the draw count and the self-normalized estimator
divides by the sum of weights. Fixed quotas assign a prescribed number of draws per
band or parent bin. Exponent 0 uses nominal patterns and exponent 1 tilts the
pattern selection toward greater depth. At this threshold the importance-weighted
fixed quotas with exponent 0 give the largest gain among the sampling methods.

### Parametric SST annual maxima

Target **0.5371% annual exceedance probability (AEP)**. The 200 runs each cover
**4,000 years**. Effective hits here are years.

<!-- begin year-designs -->

| Design | Mean estimate | Spread | Variance gain | Effective hits |
|---|---:|---:|---:|---:|
| Plain MC | 0.5505% | 22.4% | 1× | 22.0 |
| Band IS, ordinary | 0.5468% | 17.7% | 1.6× | 53.8 |
| Band IS, self-normalized | 0.5551% | 19.2% | 1.36× | 53.8 |

<!-- end year-designs -->

### Nonparametric SST events

Target **0.1279%**. The 400 runs each use **2,000 storm placements**. Stratifying
on the depth over the watershed for each storm and placement sharply narrows the
spread here. Grouping storms by catalog depth alone increases it.

<!-- begin catalog -->

| Design | Mean estimate | Spread | Variance gain | Effective hits |
|---|---:|---:|---:|---:|
| Plain MC | 0.1294% | 62.3% | 1× | 2.6 |
| Storm depth, 4 strata | 0.1329% | 71.5% | 0.759× | 2.2 |
| Pair depth, 5 strata | 0.1280% | 3.3% | 349× | 266.8 |

<!-- end catalog -->

### Mode 2 annual magnitude

Target **0.000050%**, one exceedance per two million independent draws on average.
The 1,000 stratified runs use **1,000 draws** each. Plain MC would almost always see
zero hits at this threshold. Its row uses the exact binomial variance
$`p(1-p)/1000`$, which avoids dividing by a sampled variance of zero.

<!-- begin magnitude -->

| Design | Mean estimate | Spread | Variance gain | Effective hits |
|---|---:|---:|---:|---:|
| Plain MC (exact) | 0.000050% | 4,472.1% | 1× | — |
| Uniform in probability | 0.00005001% | 3.1% | 2,030,000× | — |
| Importance weighted | 0.00005003% | 3.8% | 1,420,000× | — |

<!-- end magnitude -->

The very large gains come from stratifying the magnitude that directly determines
exceedance in this example. They cannot be transferred to a routed response that
also depends on storm pattern, soil moisture or other variables.

### When a small spread hides a wrong answer

Midpoint and uniform-in-variate quadrature approximate the probability within a bin.
They can return very similar results from run to run while missing the target.
The table reports their **relative error in the mean** at the rarest tested level.
A variance gain alone would reward biased results.

<!-- begin quadrature -->

| Experiment | Rule | Target | Mean estimate | Difference from target |
|---|---|---:|---:|---:|
| SST events | Fixed quotas, midpoint, exponent 0 | 0.1795% | 0.0899% | -49.9% |
| SST events | Fixed quotas, midpoint, exponent 1 | 0.1795% | 0.0898% | -50.0% |
| SST events | Fixed quotas, uniform in variate, exponent 0 | 0.1795% | 0.3071% | +71.1% |
| SST events | Fixed quotas, uniform in variate, exponent 1 | 0.1795% | 0.3084% | +71.8% |
| Mode 2 | Uniform in variate | 0.000050% | 0.00005137% | +2.7% |
| Mode 2 | Midpoint | 0.000050% | 0.00005403% | +8.1% |

<!-- end quadrature -->

For example, the midpoint rule with eight parent bins estimates about half of the
parametric SST target. Repeating the same coarse quadrature cannot remove that error.
The tests check quadrature against its own expectation or refine the bins to check
convergence.

## What the tests check

These are synthetic regression and consistency experiments. The targets use package
enumeration, distributions or equations from the same suite. They do not independently
certify numerical correctness, interval coverage or applicability to a real watershed.
See [Numerical qualification](../guides/numerical-qualification.md) for the additional
evidence required for those claims.

| Experiment | Synthetic problem and target | Test module |
|---|---|---|
| Nonparametric SST | 16 Gaussian storms, unequal exposures, a 14 × 14 grid and a four-cell watershed. The target enumerates all storm and placement pairs. | `tests/transposition/test_designs_against_plain_monte_carlo.py` |
| Parametric SST | 12 storms on a 10 × 10 grid. A generalized Pareto parent with threshold 10 mm, scale 8 mm and shape 0.1 is paired by rank in three bands. The fixed pattern factor ranges from 0.6 to 1.4. The target sums over bands and patterns. | `tests/sampling/test_samplers_against_plain_monte_carlo.py` |
| Mode 2 | Gumbel(30, 8) annual magnitude, 20 Gumbel bins and 50 events per bin. The target comes from the parent survival function. | `tests/sampling/test_stratify_against_plain_monte_carlo.py` |

The plots use ordinary band IS with sampling probabilities 40%, 30% and 30% from
the lowest to the highest band. The corresponding nominal probabilities are about
90%, 9% and 1%. For the event exceedance probability $`p`$, the annual target is
$`1-\exp(-3p)`$.

The regression tests use fewer replications than the tables. They check the following
properties where applicable.

1. The mean of the sampling estimates lies within five standard errors of the target.
   For $`R`$ runs with standard deviation $`s`$, the standard error of the mean is
   $`s/\sqrt{R}`$. The tables use $`s`$ to describe a single run.
2. The distance from the plain MC mean stays within five times the root sum of
   squared standard errors where plain MC can resolve the target. Methods reuse
   seeds, so this is a regression tolerance. It does not account for covariance.
3. Where checked, the mean reported variance lies between one third and three times
   the observed variance across runs.
4. The tail variance gain must reach 5× for enumerated pairs at event probabilities
   up to 3%, 2× for the targeted parametric event designs up to 1%, and 10× for the
   two Mode 2 sampling rules at AEPs up to 0.1%. There is no annual gain requirement.

Across the 105 comparisons that use sampling rules, the largest absolute deviation
from the target was 2.77 standard errors of the mean. The largest standardized
difference from plain MC was 1.71 where available. Ratios of reported to observed
variance ranged from 0.68 to 1.49. The [full results](#reproducing) also include
the 32 quadrature comparisons. Self-normalized estimates can have finite-sample bias.

## Mode 2 recipes recover their inputs

The rainfall-frequency tests check whether a generated recipe reproduces its
declared inputs. The example in `tests/recipe/test_rainfall_recovery.py` uses a
six-hour GEV point-depth curve with location 2.0 in, scale 0.6 in and shape −0.1
in the Numerics convention. It uses a 0.85 areal reduction factor, 20 Gumbel bins
from AEP 0.99 to 1e-8, and a 24-hour window. November has zero probability.
Four two-subbasin patterns have selection weights of 1, 2, 3 and 0.5 and different
eligible months.

| Input | Check | Passing result |
|---|---|---|
| Magnitude | Assemble target depths at six within-bin levels from AEP 0.05 to 5e-7 across 200 recipes | Both sampling rules recover the reduced depth curve within five standard errors. Uniform-in-probability draws also pass the variance check. |
| Season | Read months from 10,000 events | No zero-weight months occur. The counts pass the chi-squared test. |
| Storm pattern | Check selection within each sampled month | Every pattern is eligible and counts agree with the normalized eligible weights. |
| Separate random streams | Change the within-bin rule while keeping the seed | Month, pattern and start columns match exactly. |
| Areal reduction | Compare point and basin-average inputs at the same seed | Probabilities, magnitudes, weights, months and patterns match exactly. Target depth equals magnitude times the applicable factor. |
| Storm scaling | Check each routed event in both scaling modes | The scale factor equals target divided by peak. The scaled pattern matches exactly. Basin-average depth over the peak window meets the target within 1e-12 relative error. |

The magnitude test uses seeds `20261024 + r`, reads the responses through
`EventTable.from_recipe` and `assemble` with `StratifiedAnnual`, and compares
against the survival probability at the basin depth divided by 0.85. The
chi-squared tests split a total false-alarm probability of 0.001 over 12 checks.

The two quadrature rules have different targets. Across the six levels,
`uniform_in_variate` matches its quadrature expectation within five standard
errors but is 3% to 12% high relative to the parent curve. The deterministic
`midpoint` rule sums the masses of the bins with midpoints above each level.
Its errors range from −42% to +16%.

Across the original seed and five alternative seeds, the two sampling rules
differed from the target by at most 2.3 standard errors and less than 1.2%
in relative terms. Reported variance divided by observed variance ranged from
0.89 to 1.23 for `uniform_in_probability` and from 0.64 to 1.61 for
`importance_weighted`. The latter uses an approximate binomial error estimate
in this test, so the suite only asserts the variance bound for
`uniform_in_probability`. The month statistic reached at most half its critical
value and every pattern statistic stayed below 0.41 of its critical value.

## The tail bin

A bounded last bin cannot draw a magnitude above its upper limit. At AEPs of
1e-8 or less in this example it always returns zero. That gives zero spread and
**100% underestimation**. Using the full upper tail removes this bias, but 50
draws in the tail still leave considerable sampling variability.

Both approaches use 1,000 events in 20 bins. With
`MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", ...)`, 19 bins
cover the interior and the last covers the entire tail. Bias and standard
deviation below are percentages of the target AEP. The response increases
monotonically with the magnitude.

| Target AEP | Bounded bias | Bounded spread | Full-tail bias | Full-tail spread |
|---:|---:|---:|---:|---:|
| 2e-8 | −20.8% | 9.4% | 0% | 6.5% |
| 1e-8 | −100% | 0% | 0% | 0% |
| 5e-9 | −100% | 0% | 0% | 14.1% |
| 2e-9 | −100% | 0% | 0% | 28.3% |
| 1e-9 | −100% | 0% | 0% | 42.4% |
| 1e-10 | −100% | 0% | 0% | 140.7% |

`tests/sampling/test_tail_bin.py` computes the exact moments. For a target
inside bin $`j`$, the estimate is the sum of the masses above it plus the bin's
mass times its observed hit fraction. With $`M`$ draws in that bin and
conditional hit probability $`q`$, the count follows a binomial distribution.

```math
\widehat p=\sum_{k\gt j}\pi_k+\pi_j\frac{B}{M},
\qquad B\sim\mathrm{Binomial}(M,q),
\qquad \mathrm{SD}(\widehat p)=\pi_j\sqrt{\frac{q(1-q)}{M}}.
```

The tests check the exact means down to AEP 1e-12 and zero variance at the inner
edge. A separate 300-run experiment through `TotalProbabilityAssembler` checks
seven levels from 1e-2 to 1e-9 against the same five-standard-error tolerance
and variance bounds.

Dedicating one bin to the full tail leaves fewer interior bins. The root mean square
relative spread for `uniform_in_probability` between AEPs 1e-7 and
1e-2 grows from 5.93 % to 6.23 % and the largest interior `uniform_in_variate` quadrature error from 13.05 % to
14.5 %. On a Gumbel(30, 8) magnitude (Monte Carlo, 1,000 replications, levels read by the assembler's Normal-Z
inversion) the level at AEP 1e-8 is read +0.17 high with SD 0.17 (bounded: -3.82, SD 0.57) and at 1e-9 +0.88 with
SD 3.55 (bounded: -18.9, the largest event, SD 0.31); below about 1e-10 the 50 tail events rarely reach, and the
level read clamps.

## Kish effective sample size

For each run and response threshold, restrict the sums to the observations
that exceeded the threshold. Their effective sample size is

```math
N_{\mathrm{eff}} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
```

Equal weights give the actual exceedance count. Unequal weights reduce the
effective count if a few observations carry much of the weight. The tables
use storm weights for event estimates and year weights for `PoissonEvents`.
This diagnostic describes weight concentration. Use the observed variance
gain to compare precision.

The separate `ess_annual` results field applies to [water-year cells](../technical-reference/water-year-cells.md)
and [stratified estimates without an annualizing rate](../technical-reference/magnitude-stratification.md#precision-reporting).

## Reproducing

The numerical record in `verification/python/receipts/is_vs_plain_monte_carlo.json`
contains 137 results across 26 estimator and problem combinations. With the project's
test environment and the `plots` extra installed, run the following from the repository
root to repeat the long experiment and update this page.

```text
python verification/python/is_vs_plain_monte_carlo.py --output verification/python/receipts/is_vs_plain_monte_carlo.json
python verification/python/sampling_report.py
```

The first command prints the event and annual comparisons. Add `--detail` for
the per-level diagnostic table. The second command rebuilds the marked tables
and both plots from the saved record. Run that command alone to redraw the figures
without resampling. Use `--receipt` and `--page` with a copy of this page for a
separate comparison. When changing the model, budget or thresholds, review the
surrounding interpretation as well.
