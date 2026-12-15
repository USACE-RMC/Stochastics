# Within-bin precision of the magnitude stratification

The [magnitude stratification](magnitude-stratification.md) cuts the annual magnitude law into bins on a reduced-variate
scale and draws non-exceedance probabilities inside each bin by one of six within-bin rules. The volume-frequency
driver, the rainfall-frequency driver and the parent strata of parametric storm transposition all use it. This page
states a study that measures each rule's bias and spread at the bin layouts those drivers use, on a problem with a
closed-form answer, its results as recorded, and the default the package takes. The script is
`verification/python/within_bin_precision.py`; its receipt is `verification/python/receipts/within_bin_precision.json`.

## 1 Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`K`$, $`k`$ | the bins and a bin, with probability edges $`[a_k, b_k)`$ and mass $`\pi_k`$ |
| $`m`$ | events per bin |
| $`p_i`$, $`w_i`$ | an event's drawn non-exceedance probability and its weight |
| $`a`$ | an annual exceedance probability (AEP) of the ladder |
| $`\hat a`$ | the estimate of $`a`$ in one replication |
| $`R`$, $`L`$ | the replications and the AEPs of the ladder |

### The test problem

A routed response that is monotone in the magnitude exceeds its level $`x`$ exactly when the drawn probability exceeds
$`F(x)`$. For any such response the stratified estimate of an AEP $`a`$ is

```math
\hat a = \sum_i w_i \,\mathbf 1\big(p_i > 1 - a\big), \qquad (1)
```

and the truth is $`a`$. The study needs no routing and no parent law: it measures the rules' error alone.

### Metrics

Over $`R`$ replications, at each AEP of the ladder,

```math
\text{bias}_{\text{rel}} = \frac{\bar{\hat a} - a}{a}, \qquad
\text{sd}_{\text{rel}} = \frac{\mathop{\mathrm{sd}}_{R-1}(\hat a)}{a}, \qquad
\text{rmse}_{\text{rel}} = \frac{\sqrt{(\bar{\hat a} - a)^2 + \mathop{\mathrm{sd}}_{R-1}(\hat a)^2}}{a}, \qquad (2)
```

with the bias z-score $`z = (\bar{\hat a} - a)/(\mathop{\mathrm{sd}}_{R-1}(\hat a)/\sqrt R)`$. A rule's score over the ladder
is the root-mean-square relative error

```math
S = \sqrt{\frac{1}{L}\sum_{\ell=1}^{L} \text{rmse}_{\text{rel},\ell}^2}. \qquad (3)
```

Rules are ranked by $`S`$. A rule is marked biased when $`|z| \gt 4`$ at any AEP; a non-zero bias with zero spread counts as
an infinite $`z`$.

### The rule the package defaults to

`stratified_in_probability` draws one event in each of $`m`$ equal probability sub-slices of a bin,

```math
p_j = a_k + \frac{j + u_j}{m}\,(b_k - a_k), \qquad w_j = \frac{\pi_k}{m}, \qquad j = 0, \dots, m - 1, \qquad (4)
```

unbiased for the bin's contribution, with a variance no larger than that of `uniform_in_probability` (a stratified
sample within the bin [1]). With $`m = 1`$ it is `uniform_in_probability` bit for bit.

## 2 Numerical implementation

- **Design.** Every configuration stratifies AEP 0.99 to $`10^{-8}`$ (the stratification's defaults) with a configuration's
  scale and bin count. A replication draws $`m`$ uniforms per bin from NumPy's default generator, seeded once per rule
  and configuration with seed 20261113, and evaluates (1) at every AEP; $`R = 200`$.
- **AEP ladder.** 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.003, 0.001, $`3 \times 10^{-4}`$, $`10^{-4}`$, $`10^{-5}`$,
  $`10^{-6}`$. Most levels fall inside bins, where the rules differ.
- **Configurations.**

  | Configuration | Scale | $`K`$ | $`m`$ |
  |---|---|---|---|
  | volume frequency (screening preset) | Gumbel | 20 | 50 |
  | rainfall frequency | Normal | 20 | 50 |
  | SST parent strata | Normal | 8 | 50 |
  | SST parent strata | Normal | 20 | 50 |
  | SST parent strata, small budget | Normal | 8 | 10 |

  The rainfall-frequency and the 20-bin SST configurations are the same layout, so their receipt rows are identical.
- **Rules compared.** All six: `uniform_in_variate`, `uniform_in_probability`, `midpoint`, `importance_weighted`,
  `stratified_in_probability` and `importance_unbiased`. The receipt also names, per configuration, the best rule, the
  best unbiased rule, and the best of the four coded rules with and without bias.
- **Reproduction.** `python verification/python/within_bin_precision.py --output receipt.json` from the repository
  root; the run is deterministic for a given NumPy and took 2.6 s when recorded.
- **The default in code.** `stochastics.sampling.stratify.DEFAULT_WITHIN_BIN_RULE` is `stratified_in_probability`: a
  `MagnitudeStratification` built without a rule takes it, `with_tail_bin` included. A configuration dictionary
  without a rule reads `uniform_in_variate`, the rule of earlier releases. The rule has no `WithinBinRule`
  code, so `to_xml` refuses it; recipes made with it carry each event's probability and weight and replay without
  the rule. The SST parent strata identify their stratification by its XML element, so `SstParentSampler` and
  `make_stratification` refuse it (and `importance_unbiased`). A stratification built without a rule
  (`rule_is_default`) takes `stochastics.sampling.parent_strata.SST_DEFAULT_WITHIN_BIN_RULE`,
  `uniform_in_probability`, when a `ParametricTranspositionDesign` or an `SstParentSampler` copies it, and
  `make_stratification` defaults to the same rule; a rule given explicitly is kept. The recipe generators refuse `importance_unbiased`, whose weights sum to the bin mass
  only in expectation.

## 3 Parameters

| Symbol | Meaning | Value or range | US customary | SI | Argument |
|---|---|---|---|---|---|
| | sampled AEP range | 0.99 to $`10^{-8}`$ | — | — | `max_aep`, `min_aep` |
| $`K`$ | bins | 8 or 20 | — | — | `bins` (`number_of_bins`) |
| | importance scale | `gumbel` or `normal` | — | — | `scale` |
| | within-bin rule | the six tokens | — | — | `rule` |
| $`m`$ | events per bin | 10 or 50 | — | — | `events_per_bin` |
| $`R`$ | replications | 200 | — | — | `REPLICATIONS` |
| | seed | 20261113 | — | — | `SEED` |
| $`a`$ | AEP ladder | twelve values, 0.5 to $`10^{-6}`$ | — | — | `AEPS` |

Every quantity is a dimensionless probability, so the study reads the same in both unit systems.

## 4 Assumptions and limitations

- The study measures the rules' error for a response monotone in the magnitude. A non-monotone response, pattern
  sampling and routing add error it does not see.
- The exhaustive end bins carry an error no within-bin rule removes unless the tail bin is set
  ([magnitude stratification](magnitude-stratification.md)); in the 8-bin layouts the AEP $`10^{-6}`$ lies in the last
  bin.
- One seed and 200 replications per rule and configuration. The biased mark is a screening threshold applied at
  twelve AEPs, not a test with a family-wise level.
- The ranking holds for these layouts and budgets. For the SST parent strata, which refuse the two rules without a
  `WithinBinRule` code, the package takes `uniform_in_probability`: it is not marked biased in any SST layout, while
  `importance_weighted`, the better coded rule at 50 events a bin, is marked biased at 10 events a bin.

## 5 Validation

| Evidence | Kind | Where |
|---|---|---|
| The study: six rules, five layouts, 200 replications, closed-form truth | Monte Carlo against closed form | `verification/python/within_bin_precision.py`, `verification/python/receipts/within_bin_precision.json` |
| `stratified_in_probability`: one point per sub-slice, $`m = 1`$ equal to `uniform_in_probability`, unbiased within 4 SE over 2,000 replications at AEPs $`10^{-2}`$, $`10^{-4}`$, $`10^{-6}`$ (GEV magnitude, Gumbel scale), variance not larger than `uniform_in_probability`; the default for new stratifications; refusals by the XML element, the parent strata and (for `importance_unbiased`) the recipe generators | closed form, Monte Carlo, refusal | `tests/sampling/test_stratify_rules.py` |
| The four coded rules against plain Monte Carlo on a Gumbel(30, 8) magnitude at the screening configuration | numerical verification | `tests/sampling/test_stratify_against_plain_monte_carlo.py` |

### Results of the study

The scores (3) recorded in the receipt:

| Rule | Volume, Gumbel 20 × 50 | Rainfall / SST, Normal 20 × 50 | SST, Normal 8 × 50 | SST, Normal 8 × 10 |
|---|---|---|---|---|
| `stratified_in_probability` | **0.0084** | **0.0156** | **0.0379**\* | 0.2922 |
| `importance_unbiased` | 0.0505 | 0.0621 | 0.1301 | **0.2886** |
| `importance_weighted` | 0.0574 | 0.0710 | 0.1635 | 0.4306\* |
| `uniform_in_probability` | 0.0585 | 0.0801 | 0.2133 | 0.4732 |
| `uniform_in_variate` | 0.1116\* | 0.2282\* | 1.5317\* | 1.6833\* |
| `midpoint` | 0.3004\* | 0.2985\* | 0.5929\* | 0.5929\* |

\* marked biased ($`|z| \gt 4`$ at some AEP).

- **`stratified_in_probability`** has the lowest score in four of the five configurations, three to six times below
  the next rule at 50 events a bin. In the volume configuration its largest relative bias over the ladder is
  $`-0.23\,\%`$ and its relative RMSE is at most 1.2 % at every AEP. In the 8 × 50 configuration two AEPs mark it biased:
  at 0.1 the replicates agree to rounding (relative SD $`2 \times 10^{-15}`$) around a relative offset of
  $`9 \times 10^{-6}`$, and at $`10^{-6}`$, in the last bin, $`z = -4.9`$ with a relative bias of $`-0.32\,\%`$. With 10 events
  a bin it is second to `importance_unbiased` by 0.004 in score: its RMSE is lower at ten of the twelve AEPs and higher
  at $`3 \times 10^{-4}`$ and $`10^{-5}`$ (0.66 and 0.70 against 0.37 and 0.38).
- **`importance_unbiased`** is never marked biased and is the most even across AEPs, with several times the spread of
  `stratified_in_probability` at 50 events a bin.
- **`uniform_in_probability`** and **`importance_weighted`** are not marked biased at 50 events a bin (scores 0.057
  to 0.21). With 10 events a bin `importance_weighted` is marked biased (largest relative bias $`+22\,\%`$), the
  self-normalized ratio bias at small $`m`$; it is the best coded rule at 50 events a bin and `uniform_in_probability`
  the best unbiased coded rule at 10.
- **The quadrature rules** are biased between bin edges: `uniform_in_variate` up to $`+13\,\%`$ (volume), $`+43\,\%`$
  (rainfall) and $`+426\,\%`$ (8 × 50); `midpoint` up to $`-46\,\%`$, $`-52\,\%`$ and $`+92\,\%`$. `midpoint` has zero spread,
  so any bias marks it.

These results support the default for the rainfall- and volume-frequency designs. They are a numerical study of the
quadrature on a known answer, not a qualification of any basin study.

## 6 References

1. W. G. Cochran, *Sampling Techniques*, 3rd ed. New York, NY, USA: Wiley, 1977 (stratified estimation).
2. A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013 (stratification and self-normalized importance
   sampling).
