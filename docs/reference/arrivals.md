# Storm-arrival count models

`stochastics.transposition.arrivals` holds the laws for how many storms a synthetic year contains, and how each law
turns per-storm exceedance probabilities into annual ones. Poisson is the default. Every Poisson member reproduces the
functions of `stochastics.transposition.rate` bit for bit, so a study that never names another law sees no change.

## The annual link

A synthetic year holds $`N`$ storms whose marks, given $`N`$, are independent draws of the storm mark law. With
$`G(s) = E[s^N]`$ the probability generating function of the count, the annual maximum of a response that is
independent from storm to storm satisfies

```math
P(M \le x) = G\bigl(1 - S(x)\bigr), \qquad \mathrm{AEP}(x) = 1 - G\bigl(1 - S(x)\bigr), \qquad (1)
```

where $`S(x)`$ is the per-storm exceedance probability. Expanding (1) gives
$`\mathrm{AEP} \approx \lambda S - E[N(N-1)]\,S^2/2`$ with $`\lambda = G'(1)`$. At a fixed mean, the count law moves the
frequent end of the curve, not its rare end.

| Family | $`G(s)`$ | Class | Parameters |
|---|---|---|---|
| `poisson` | $`\exp(-\lambda(1-s))`$ | `PoissonArrivals` | rate $`\lambda`$ |
| `binomial` | $`(1 - \lambda(1-s)/n)^n`$ | `BinomialArrivals` | rate, integer trials $`n`$ (underdispersed) |
| `negative-binomial` | $`(1 + \lambda(1-s)/k)^{-k}`$ | `NegativeBinomialArrivals` | rate, shape $`k`$ (a Gamma year frailty) |
| `empirical` | $`\frac1Y\sum_t (1 - a + a s)^{n_t}`$, $`a = \lambda/\bar n`$ | `EmpiricalYearArrivals` | rate, the record's per-year counts |
| `water-year-coupled` | $`\frac{1}{n_W}\sum_W \prod_c \bigl(1 + \lambda S_c(1-s)/(k_c + \bar n_c)\bigr)^{-(k_c + n_{Wc})}`$ | `WaterYearCoupledArrivals` | rate, depth classes, class shapes, per-water-year class counts |

An infinite binomial $`n`$ or negative-binomial $`k`$ is the Poisson boundary, and that case takes the Poisson code path
bit for bit. Thinning by an independent keep probability $`r`$ (`thinned(r)`) stays within every family; for the
negative binomial, $`k`$ is unchanged.

The water-year-coupled law ties a synthetic year's activity in each depth class to the record water year the year
draws for its initial conditions, so storm counts and antecedent states come from the same year. Its activities are
Gamma draws (`activity="gamma"`, which reproduce the record's class mean and variance; the default) or their
posterior means (`activity="posterior-mean"`).

## Fitting a law to the record

`year_class_counts` counts the record's storms per water year and depth class. A water year with no storm counts as
zero. `fit_arrival_model` fits $`\lambda`$ jointly with the family's count parameters.
Poisson rates use Garwood limits. Negative binomial and maximum-likelihood coupled fits profile the
shape parameters. Coupled moment fits hold their estimated shapes fixed. Empirical rates use a normal
interval from the record. Binomial point estimates maximize over integer trial counts. **Binomial rate
limits condition on the fitted trial count**, including the Poisson limit. For example, counts
`[0,1,1,2,3,1,0,1,2,2,1,1]` give 3 trials, rate 1.25 and conditional 95% limits [0.79653, 1.73792].
Profiling trials separately at each rate would give about [0.79318, 1.79320].
The fit record identifies the choice in `rate_interval_method`. The binomial `shape_intervals`
entry repeats the trial estimate at both ends. It conveys no uncertainty in the trial count.
The coupled model computes each individual shape interval at the fitted rate.

The likelihood-ratio test at the negative-binomial Poisson boundary uses the null law
$`\tfrac12\chi^2_0 + \tfrac12\chi^2_1`$ (Self and Liang, 1987). `bootstrap_arrival_fits` refits each year-block
replicate. `iid_mark_test` tests whether disjoint depth classes share one year frailty.

```python
import numpy as np
from stochastics.transposition.arrivals import (NegativeBinomialArrivals, PoissonArrivals, fit_arrival_model,
                                                year_class_counts)

survival = np.array([0.5, 0.1, 0.01, 0.001])          # per-storm exceedance probabilities
poisson = PoissonArrivals(rate=12.0)
negbin = NegativeBinomialArrivals(rate=12.0, shape=4.0)
assert np.allclose(poisson.annual_aep(survival), 1.0 - np.exp(-12.0 * survival))
assert np.all(negbin.annual_aep(survival) <= poisson.annual_aep(survival))   # overdispersion lowers the frequent end

water_years = [2001, 2001, 2001, 2002, 2004, 2004, 2004, 2004, 2004]
depths = [1.2, 2.5, 0.8, 1.9, 1.1, 3.0, 1.4, 0.9, 2.2]
counts = year_class_counts(water_years, depths, boundaries=[0.5], water_years=[2001, 2002, 2003, 2004])
fit = fit_arrival_model(counts, [1.0], "negative-binomial", water_years=[2001, 2002, 2003, 2004], boundaries=[0.5])
statistic, p_value = fit.poisson_test                  # the test of the Poisson boundary
record = fit.model.provenance()                        # what a recipe records for the law
```

`record_count_law(family, rate, ...)` is the one fit of a study's count law to its record: the recipe's
`resolve_arrivals` reads it, and so does each complete-year replicate under `count_law="refit"`
([Rainfall uncertainty classes](uncertainty.md)), on the replicate's record years.

## Year layouts and streams

`stochastics.recipe.sst.lay_years` lays synthetic years under any law, and `lay_poisson_years` is its Poisson case.
A Poisson layout writes nothing new to a recipe. Under any other law the recipe records
`configuration.arrival_model`: the family, its parameters as G17 text, the class boundaries, the SHA-256 of the
record counts and the water-year list, and the fit's fingerprint. Two named streams carry the extra draws:

| Stream | Draws |
|---|---|
| `ArrivalYears.Activity` | the uniforms behind the Gamma year activities and the empirical record-year picks |
| `ArrivalYears.Slots` | the uniforms behind the binomial and empirical slot layouts |

### What a coupled layout conditions on

`lay_years` draws the record years first so the initial-condition step can reproduce them. It draws
class activities for those years and holds each supplied class total fixed. Given these quantities,
the allocation is multinomial with probabilities proportional to each year's activity in that class.
New coupled recipes label this target in `configuration.arrival_model.conditioning`.

Conditioning the joint model on the total alone would also reweight the year and activity draws.
For one class with rate λ, activities `a_y` and total `N`, that weight is the probability of observing
`N` under a Poisson law with mean `λ sum_y a_y`. Consider 60 events over two years, rate 30 and two
equally likely activities 1/9 and 17/9. The four ordered activity pairs have equal probability under
the shared-year design. The chance that year one gets at least 45 events is about 0.25003. Weighting
the four pairs by the total-count likelihood gives about 0.5. These probabilities describe a count
event. An effect on basin exceedance depends on the responses and initial conditions.

## Limits

- `require_poisson` refuses the Poisson-GPD to GEV conversion under any other law. That mapping holds for Poisson
  arrivals only.
- `require_same_count_law` refuses importance sampling whose proposal and target count laws differ.
- The empirical law needs $`\lambda \le \bar n`$, because it thins the record's years and cannot add storms to them.
- The laws live only in Stochastics, which decides every sampling question; a model reads the drawn counts.

## References

- Langbein, W. B. (1949). Annual floods and the partial-duration flood series. *Transactions, American Geophysical
  Union*, 30(6), 879–881. doi:10.1029/TR030i006p00879
- Self, S. G., and Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio
  tests under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605–610.
  doi:10.1080/01621459.1987.10478472
