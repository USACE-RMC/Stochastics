# Frequency estimators

A recipe's weighted events, joined with the responses a model routed from them, integrate into an annual
frequency curve through one of four measures of `stochastics.postprocess.measures`, chosen by the recipe's
weight scope (`measures.from_weight_scope`). This page states the estimators, their Monte Carlo errors and the
effective sample size, and what each assumes about the weights. The implementation, grids, products and
refusals are on [Frequency-curve post-processor](../reference/postprocess.md).

## Mathematical formulation

Every measure reads

```math
\mathop{\mathrm{AEP}}(x) = A\Big(\sum_u W_u \,\mathbf 1(v_u > x)\Big) \qquad (1)
```

over a unit axis $`u`$ (events, synthetic years or enumerated pairs) with strict exceedance and a link $`A`$.

**Stratified estimator** (`StratifiedAnnual`; scope `fixed-quota-event`: Mode 1, Mode 2 and the fixed-quota
SST designs). Events $`e`$ in strata $`j`$ with masses $`\pi_j`$ and weights $`w_e`$ ($`\sum_{e \in j} w_e = \pi_j`$):

```math
\hat S(x) = \sum_e w_e \,\mathbf 1(v_e > x), \qquad
\widehat{\mathop{\mathrm{Var}}}\,\hat S(x) = \sum_j \frac{\pi_j^2 \,\hat p_j (1 - \hat p_j)}{K_j - 1}, \qquad (2)
```

$`\hat p_j`$ the stratum's weighted share above $`x`$ and $`K_j`$ its contributing events (strata with fewer than two
are skipped). For equal weights $`\pi_j / M`$ within a stratum this is Cochran's stratified mean and its variance.
The link is the identity for the rainfall and volume designs (each event is an annual magnitude) and the
Poisson link for storm transposition,

```math
\mathop{\mathrm{AEP}}(x) = 1 - \exp\!\big(-\Lambda_b \min(\hat S, 1)\big), \qquad
\mathop{\mathrm{SE}}_{\mathop{\mathrm{AEP}}} = \Lambda_b \, e^{-\Lambda_b \hat S}\, \mathop{\mathrm{SE}}_{\hat S}, \qquad (3)
```

($`\Lambda_b`$ the basin storm rate of [the designs page](sst-designs.md), equation 3; the delta method gives the
standard error). A missing event's weight is shared within its stratum (`renormalize_within_bin`; a stratum
whose surviving events all weigh zero surrenders its mass to `unaccounted_mass`) or counted as non-exceeding
(`treat_as_non_exceeding`); skipped events are non-exceeding mass.

Within a stratum the weights can be self-normalized ([designs](sst-designs.md), equation 8, and the
`importance_weighted` magnitude rule): $`w_e = \pi_j r_e / \sum_{k \in j} r_k`$. That is a ratio estimator within
the stratum, consistent with an $`O(1/K_j)`$ bias.

**Ordinary and self-normalized importance sampling** (`PoissonEvents`; scope `iid-event`). IID events with full
likelihood ratios $`L_e`$ fill $`N`$ synthetic years with Poisson counts; a year's weight is
$`W_y = \exp(\sum_{e \in y} \ln L_e)`$ (1 for an empty year) and $`M_y`$ is its maximum routed response ($`-\infty`$
when it has none, so it exceeds no level; on non-negative responses this reads as 0 at every level $`x \ge 0`$). Then

```math
\hat p_{\text{ord}}(x) = \frac{1}{N} \sum_y W_y \,\mathbf 1(M_y > x), \qquad
\hat p_{\text{sn}}(x) = \frac{\sum_y W_y \,\mathbf 1(M_y > x)}{\sum_y W_y}, \qquad (4)
```

```math
\mathop{\mathrm{SE}}_{\text{ord}} = \frac{\mathop{\mathrm{sd}}_{N-1}\{W_y \mathbf 1(M_y > x)\}}{\sqrt N}, \qquad
\mathop{\mathrm{SE}}_{\text{sn}} = \frac{\sqrt{\sum_y W_y^2 \,\big(\mathbf 1(M_y > x) - \hat p_{\text{sn}}\big)^2}}{\sum_y W_y}. \qquad (5)
```

The ordinary estimator is unbiased when the target and proposal year laws share the arrival rate; the
self-normalized estimator is a ratio estimator with an $`O(1/N)`$ bias and is robust to a constant error in the
weights. The measure reports the other normalization beside the chosen one.

**Annual maxima** (`AnnualMaximum`; scopes `annual-maximum`, `nominal-year`). Parametric annual strata (scope `fixed-quota-annual`) are read by `StratifiedAnnual`, or laid over water-year cells by `WaterYearCells(count_law="annual")`, with the identity link and no annualizing rate. One unit per
synthetic year with plotting positions $`F_i = (i - \alpha)/(n + 1 - 2\alpha)`$, $`\alpha = 0`$ (Weibull), 0.5 (Hazen)
or 0.44 (Gringorten); importance-weighted years use $`F_i = (c_i - \alpha w_i)/(W + (1 - 2\alpha) W / n)`$ with $`c_i`$
the running weight.

**Enumerated pairs** (`EnumeratedPairs`). The exact nominal measure of every storm-placement pair:
$`\mathop{\mathrm{AEP}}(x) = 1 - \exp(-\Lambda_b S(x))`$ with no Monte Carlo error.

**Kish effective sample size.** Over the units exceeding a level,

```math
\mathop{\mathrm{ESS}} = \frac{\big(\sum w\big)^2}{\sum w^2}, \qquad (6)
```

computed from relative weights $`w / \max w`$ (or $`e^{\ln w - \max \ln w}`$) so the squares do not overflow. Under
plain Monte Carlo it is the count of exceeding units; it measures how many equally weighted units the weighted
tail is worth (Kish 1965). Events are the units of the event estimators and the stratified measure, synthetic
years of `PoissonEvents`. The annual effective sample size (`ess_annual` of the results contract) is defined
for the [water-year cell estimator](water-year-cells.md) and for the stratified measure read without an
annualizing rate ([magnitude stratification](magnitude-stratification.md#precision-reporting)), as their
simulation effective years.

**Level inversion.** A level at an AEP inverts (1): the distinct responses in descending order against their
cumulative exceedance, read by RMC.Numerics `OrderedPairedData` with the standard-normal transform on probability
and the ends held. The smallest response is an atom when it holds mass, decided by mass (the generalized inverse
of the step function) and not by the number of tied events; a lone support point is an atom when it holds mass or two or more
events tie at it, and its value is then the level at every AEP.

## Numerical implementation

- The survival kernel sorts the responses with their weights once per realization and target and accumulates
  suffix sums; tied values are merged before the read.
- Year accumulation (`stochastics.sampling.annual.accumulate_years`) sums log weights per year and takes year
  maxima, then (4) and (5) are evaluated over a threshold grid.
- A cloud-compute run's fan-in joins its jobs' responses with the planner's whole recipe, so (2) reads the
  planner's weights unchanged (contracts Section 30.10).

## Parameters

| Symbol | Meaning | Units |
|---|---|---|
| $`x`$, $`v`$ | response level and responses | the response's own unit (cfs, ft, in, or SI) |
| $`w`$, $`W`$ | event and year weights | probability mass (dimensionless) |
| $`\Lambda_b`$ | basin storm rate | events per year |
| $`N`$ | synthetic years | count |
| $`\alpha`$ | plotting-position constant | dimensionless |

## Assumptions and limitations

- The post-processor does not check that a design's weights describe the frequency of its inputs; the weights
  are the sampling design's.
- The standard errors are simulation error conditional on fixed model parameters, not knowledge or fitting
  uncertainty, which the knowledge-uncertainty realizations and the uncertainty products address separately.
- Fixed-quota and annual rows are not IID Poisson events: reading them through `PoissonEvents` is refused
  (`fixed-quota-as-iid`, `annual-as-iid`).
- A proposal tuned for event exceedance can give annual weights of large variance, because a year's ratio is the
  product of its events' ratios; the validation record shows a variance ratio below 1 at common levels for such
  a proposal. Choose the proposal for the quantity that is read.
- The quadrature magnitude rules estimate their quadrature expectation ([magnitude
  stratification](magnitude-stratification.md)); (2) is then unbiased for that quadrature expectation, which equals the parent law's exceedance only at the inner bin edges.

## Validation

| Evidence | Kind | Where |
|---|---|---|
| The survival kernel, the Poisson link and its standard error, the Kish size from weights and log weights, the importance-sampled annual maximum | regression with closed-form cases | `tests/postprocess/test_postprocess_survival.py`, `tests/postprocess/test_postprocess_measures.py`, `tests/postprocess/test_postprocess_events.py` |
| Sampling designs, normalizations and Kish sizes against the stated synthetic targets and plain Monte Carlo: deviations, reported against observed variance, variance ratios; target independence must be assessed separately | regression and consistency; independent numerical acceptance requires a qualifying reference | [Importance sampling against plain Monte Carlo](../reference/sampling-verification.md) |

Independent analytic and enumerated examples, a NumPy-generated Poisson/exponential
world, and unchanged NOAA empirical year blocks qualify the tested conditional
statistical calculations under their stated assumptions. The
[numerical qualification guide](../guides/numerical-qualification.md) records the
independence, parameter conventions, tolerances and scope of these checks.

**Real-basin predictive validity, catalog representativeness and uncertainty-interval
coverage remain unqualified by these checks.** Numerical agreement and conditional
known-world validation do not qualify those broader applications or override
retained failed uncertainty-applicability results.

## References

- Cochran, W. G. (1977). *Sampling Techniques*, 3rd ed. Wiley.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Owen, A. B. (2013). *Monte Carlo Theory, Methods and Examples* (ordinary and self-normalized importance
  sampling, their errors and the effective sample size).
- Gringorten, I. I. (1963). A plotting rule for extreme probability paper. *Journal of Geophysical Research*,
  68(3), 813-814.
- Hazen, A. (1914). Storage to be provided in impounding reservoirs for municipal water supply. *Transactions of
  the American Society of Civil Engineers*, 77(1), 1539-1640. doi:10.1061/TACEAT.0002563.
- Weibull, W. (1939). *A Statistical Theory of the Strength of Materials*. Ingeniörsvetenskapsakademiens
  Handlingar 151, Stockholm (no DOI).
- Cunnane, C. (1978). Unbiased plotting positions: a review. *Journal of Hydrology*, 37(3-4), 205-222.
  doi:10.1016/0022-1694(78)90017-3.
