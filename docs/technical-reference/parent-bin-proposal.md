# Parent-bin proposal for Poisson-year parametric SST

A parametric storm-transposition design draws each event's magnitude from a parent law (a peaks-over-threshold
generalized Pareto mark, or the event law of an annual GEV at the parent's arrival rate) and pairs it with a
catalog pattern aligned with that magnitude ([parametric SST](parametric-sst.md)). With a magnitude stratification
(parent strata), the magnitude of a Poisson-year event can be importance-sampled: its bin is drawn from an IID
proposal over the bins instead of their nominal masses, and the event carries its full likelihood ratio. The code is
`stochastics.sampling.parent_strata.SstParentSampler.sample_iid_rows` and the `proposal_probabilities` argument of
`stochastics.recipe.sst.generate_sst_poisson_years` (and of `generate_sst_parent_events` under an IID scope).

## 1 Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`K`$, $`b`$ | the parent bins and a bin |
| $`0 = e_0 \lt e_1 \lt \dots \lt e_K = 1`$ | the bin edges in the parent's event non-exceedance probability |
| $`m_b`$ | the nominal bin mass, $`e_{b+1} - e_b`$ ($`\sum_b m_b = 1`$) |
| $`\alpha_b`$ | the proposal probability of bin $`b`$ ($`\alpha_b \gt 0`$, $`\sum_b \alpha_b = 1`$) |
| $`p`$, $`d`$ | an event's parent non-exceedance probability and its target magnitude (basin-average depth) |
| $`q(j \mid d)`$, $`\tilde q(j \mid d)`$ | the nominal and proposal conditional probabilities of pattern pair $`j`$ |
| $`r_j(d)`$ | the conditional pattern ratio $`q(j \mid d) / \tilde q(j \mid d)`$ |
| $`L`$ | the event's full likelihood ratio |
| $`\lambda`$ | the parent's arrival rate, events a year |
| $`\delta`$ | the defensive share of a proposal |

### The proposal and its likelihood ratio

The stratification's interior cuts are extended through 0 and 1, so the $`K`$ bins cover the whole event law with the
exhaustive masses $`m_b`$ of the [magnitude stratification](magnitude-stratification.md), equation (1). An event draws

```math
b \sim \alpha, \qquad p = e_b + u \, m_b, \quad u \sim U(0, 1), \qquad d = F^{-1}(p), \qquad (1)
```

so within its bin $`p`$ is uniform in probability, as under the nominal law. The pattern is then drawn from the
conditional proposal $`\tilde q(\cdot \mid d)`$ of the design (the nominal pattern law, its depth tilt, or a site
tilt). The event's density under the proposal is $`\alpha_b / m_b`$ times that of the nominal law in $`p`$, times
$`\tilde q / q`$ in the pattern, so its likelihood ratio is

```math
L = \frac{m_b}{\alpha_b} \, r_j(d), \qquad r_j(d) = \frac{q(j \mid d)}{\tilde q(j \mid d)}. \qquad (2)
```

The ratio is exact: $`E_{\alpha, \tilde q}[L] = \sum_b \alpha_b \,(m_b/\alpha_b) \,E_{\tilde q}[r] = 1`$, and for any
response $`f`$, $`E_{\alpha,\tilde q}[L f] = E_{\text{nominal}}[f]`$. With $`\alpha_b = m_b`$ the parent factor is one; with
the nominal pattern law $`r = 1`$.

### Poisson years and their reading

The year counts keep the parent's rate: synthetic year $`y`$ holds $`N_y \sim \mathop{\mathrm{Poisson}}(\lambda)`$ parent
events, each drawn independently from (1). The events are therefore IID draws of the proposal, with a target event
rate $`\lambda`$, and the event exceedance rate at a level $`x`$ is estimated by

```math
\hat \Lambda(x) = \lambda \, \frac{1}{n} \sum_{e=1}^{n} L_e \,\mathbf 1(v_e > x), \qquad (3)
```

unbiased for $`\lambda P(V \gt x)`$. The recipe is read as importance-weighted events over water-year cells: re-laid with
`lay_cells(..., replace_years=True)` as one stratum of weights $`L_e`$, each cell's event exceedance is the ordinary
mean of (3) inside the cell, and the annual exceedance is equation (1) of the
[water-year cell estimator](water-year-cells.md). Reading the original Poisson years with year weights
$`W_y = \prod_{e \in y} L_e`$ is also possible (`PoissonEvents`), but the variance of a product grows with the events
a year; the cell reading never forms one.

### Variance and defensive proposals

For a response $`f = \mathbf 1(v \gt x)`$ the variance of one term of (3) is

```math
\mathop{\mathrm{Var}}(L f) = \sum_b \frac{m_b^2}{\alpha_b}\, E\!\left[r^2 f \mid b\right] - P(V > x)^2. \qquad (4)
```

A proposal that puts more draws in the rare bins lowers (4) at rare levels, but a bin with $`\alpha_b \ll m_b`$ inflates
it everywhere that bin contributes. A defensive proposal [1]

```math
\alpha_b = \delta \, m_b + (1 - \delta)\, h_b, \qquad 0 < \delta \le 1, \qquad (5)
```

with $`h`$ any emphasis distribution over the bins, bounds the parent factor, $`m_b / \alpha_b \le 1/\delta`$, so no event
can dominate through its magnitude alone, and the second moment in (4) is at most $`\delta^{-1}`$ times the
second moment $`E[r^2 f]`$ under the nominal parent. The common parent ratio is also bounded by $`\max_b m_b / \alpha_b`$ for any proposal over finitely many
bins; the defensive share makes that bound explicit and independent of the bin layout.

## 2 Numerical implementation

- **Drawing.** `sample_iid_rows` selects the bin of each bin uniform from the compensated cumulative table of
  $`\alpha`$ (strict-greater search), draws $`p`$ uniformly in probability within the bin from the magnitude uniform
  (whatever the stratification's within-bin rule, which governs fixed quotas only), maps the survival $`1 - p`$ through
  the parent quantile in one batch, and draws the pattern from the pattern uniform. Each row's parent weight is
  $`m_b/\alpha_b`$, its conditional ratio $`r_j(d)`$ and its combined weight their product.
- **Recipe columns.** In the `iid-event` recipe of `generate_sst_poisson_years`, `weight` is $`L`$ and `log_weight`
  $`\ln L`$; `raw_weight` carries the conditional pattern ratio $`r_j(d)`$; `stratum_id` names the parent bin; and
  `nonexceedance` the parent draw's $`p`$. The configuration records `parent_proposal_probabilities`. The arrival rate
  in the annualization is the parent's, unchanged by the proposal. Without a proposal the draws and the recipe are
  those of the nominal parent strata bit for bit, and the configuration has no proposal entry.
- **Streams.** The bins, magnitudes and patterns read the parent-event streams of the nominal sampler, and the year
  counts the parent year-count stream; the proposal changes how a bin uniform maps to a bin, not the streams.
- **Refusals.** A proposal is refused without parent strata (`ValueError` naming `proposal_probabilities`), when it
  does not hold one finite positive probability per bin, or when its sum departs from one by more than $`10^{-12}`$.
  Fixed-quota scopes refuse an IID proposal. A draw that reaches an unrepresentable endpoint, or a combined weight that
  is not finite and positive, raises `RuntimeError`; no tail clipping or redraw is performed.
- **Cell layout.** `lay_cells` refuses Poisson years that hold catalog events below the parent threshold (the
  `empirical` below-threshold rule adds events at a rate beside the parent's, which one cell rate cannot read). Use
  `below_threshold="zero-event"`, or a parent whose rate covers the storm rate.
- **Routing.** A model routes the cell-laid recipe through `routing_recipe`, one event a year in row order; the
  responses are joined back to the laid recipe, whose weights the cell estimator reads under
  `normalization="ordinary"`.

## 3 Parameters

| Symbol | Meaning | Valid range | US customary | SI | Argument |
|---|---|---|---|---|---|
| $`\alpha_b`$ | parent-bin proposal | $`K`$ finite positive values summing to one | — | — | `proposal_probabilities` |
| $`K`$, edges | bins of the parent strata | from the design's `MagnitudeStratification` | — | — | `magnitude` of the design |
| $`\lambda`$ | parent arrival rate | finite, positive | events/yr | events/yr | the parent definition |
| $`d`$ | target magnitude | non-negative | in | mm | the parent's depth unit |
| | synthetic years | integer $`\ge 1`$ | — | — | `years` |
| | master seed | $`[0, 2^{31})`$ | — | — | `master_seed` |
| | below-threshold rule | `empirical` or `zero-event` (cells need `zero-event` or full rate cover) | — | — | `below_threshold` |
| | storm rate for the `empirical` rule | finite, positive | events/yr | events/yr | `storm_rate` |
| | skip threshold on basin depth | finite, $`\ge 0`$ | in | mm | `minimum_basin_depth` |
| $`\delta`$ | defensive share (caller's construction) | $`(0, 1]`$ | — | — | built into `proposal_probabilities` |

The likelihood ratios and probabilities are dimensionless.

## 4 Assumptions and limitations

- The ratio (2) is exact only for the parent law and pattern law the design declares; the proposal changes the
  sampling, never the target.
- The proposal is IID over bins. It does not stratify: the number of events in a bin is random. Fixed quotas per
  annual stratum are a separate design (`generate_sst_fixed_quota(..., weight_scope="fixed-quota-annual")`).
- The package does not choose $`\alpha`$. A proposal tuned to one site or level can raise the variance elsewhere,
  through (4); a defensive share keeps the parent ratios bounded but does not bound the pattern ratio $`r`$.
- Annual draws are never Poisson events: the proposal applies to the event law of Poisson years only.

## 5 Validation

| Evidence | Kind | Where |
|---|---|---|
| Bins drawn with the proposal's frequencies (within 5 binomial SE over 3,000 years); `log_weight` equal to $`\ln(m_b/\alpha_b) + \ln`$ `raw_weight` within $`10^{-12}`$; the proposal recorded; the arrival rate unchanged | closed form, regression | `tests/recipe/test_parametric_cells.py` |
| Refusal of a proposal without parent strata or of the wrong length | refusal | `tests/recipe/test_parametric_cells.py` |
| The weighted exceedance rate of a tail-leaning proposal agrees with nominal draws of the same law within 4 combined SE (4,000 years each) | Monte Carlo | `tests/recipe/test_parametric_cells.py` |
| A proposal recipe re-laid over one water year: the cell estimate equals $`1 - e^{-\lambda \overline{L \mathbf 1}}`$ of its events (rel. $`10^{-12}`$) | closed form | `tests/recipe/test_parametric_cells.py` |
| A proposal recipe over three water years through `WaterYearCells` equals the direct cell estimate in both normalizations (rel. $`10^{-12}`$), reading the likelihood ratio once | regression | `tests/postprocess/test_postprocess_importance_cells.py` |
| IID parent-bin proposals (proportional to $`\sqrt{m_b}`$) at pattern exponents 0 and 1 against plain Monte Carlo and the exact finite truth: agreement within 5 SE and a tail variance reduction of at least a factor of 2 at event exceedances at or below 0.01; without a proposal or tilt, ordinary and self-normalized reads equal (rel. $`10^{-12}`$) | known answer, Monte Carlo | `tests/sampling/test_samplers_against_plain_monte_carlo.py` |

These checks verify the ratio, its bookkeeping and its unbiasedness on synthetic catalogs. They do not qualify a
proposal's precision on a real basin.

## 6 References

1. T. Hesterberg, "Weighted average importance sampling and defensive mixture distributions," *Technometrics*,
   vol. 37, no. 2, pp. 185–194, 1995, doi: 10.1080/00401706.1995.10484303.
2. A. Owen and Y. Zhou, "Safe and effective importance sampling," *J. Amer. Statist. Assoc.*, vol. 95, no. 449,
   pp. 135–143, 2000, doi: 10.1080/01621459.2000.10473909.
3. A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013 (importance sampling and its variance).
