# Water-year cell estimator

A storm-transposition run with per-year initial conditions draws, for every synthetic year, one record water year
$`W`$ (its reservoir pools, soil deficits and baseflow), then a Poisson number of storms, each independent given
$`W`$. The water year can matter more than the storm: at a reservoir, the rarest outflows often come from ordinary
storms falling on full pools. The water-year cell estimator enumerates the water years instead of drawing them,
samples only the storms inside each, and never forms a product of event weights over a year. The code is
`stochastics.sampling.cells` (the estimator), `stochastics.recipe.cells` (the layout and its inputs), the
`cell_years` argument of `stochastics.recipe.initial_conditions.add_initial_conditions`, and the post-processor
measure `stochastics.postprocess.measures.WaterYearCells`.

## 1 Mathematical formulation

### Notation

| Symbol | Meaning |
|---|---|
| $`c`$ | a cell: a record water year, or a pseudo-year inside one |
| $`C`$, $`M`$ | the record water years of the layout and the pseudo-years of each |
| $`m_c`$ | the cell's target mass ($`1/(CM)`$ for the layout's equally likely pseudo-years) |
| $`\lambda_c`$ | the Poisson event rate of the cell, events a year |
| $`s`$, $`\pi_{cs}`$ | a stratum of the event law inside the cell and its target mass ($`\sum_s \pi_{cs} = 1`$) |
| $`n_{cs}`$ | the events of cell $`c`$ and stratum $`s`$ |
| $`w_e`$ | an event's weight inside its stratum: a relative ratio (self-normalized) or an exact likelihood ratio (ordinary) |
| $`x_e`$, $`q`$ | an event's routed response and a level (strict exceedance) |
| $`P_c(q)`$, $`\Lambda_c(q)`$ | the cell's event exceedance $`P(X \gt q \mid c)`$ and its exceedance rate $`\lambda_c P_c(q)`$ |
| $`g(\Lambda)`$ | the Poisson link $`1 - e^{-\Lambda}`$ |

### The annual exceedance over cells

Given $`W = c`$, events arrive as a Poisson process of rate $`\lambda_c`$ and exceed $`q`$ independently with probability
$`P_c(q)`$, so the annual maximum exceeds $`q`$ with probability $`g(\Lambda_c(q))`$. Averaging over the cells,

```math
P(M > q) = \sum_c m_c \left[1 - e^{-\Lambda_c(q)}\right], \qquad \Lambda_c(q) = \lambda_c P_c(q). \qquad (1)
```

The water year is integrated exactly, so it adds no sampling noise; any design may sample the event law inside a
cell. Under the **annual count law** (one event a year: annual-strata recipes) the link is the identity,
$`P(M \gt q) = \sum_c m_c P_c(q)`$.

### The self-normalized estimator

With strata and relative weights (only their ratios within one stratum of one cell matter),

```math
\hat P_c(q) = \sum_s \pi_{cs} \, \hat p_{cs}, \qquad
\hat p_{cs} = \frac{\sum_{e \in cs} w_e \, \mathbf 1(x_e > q)}{\sum_{e \in cs} w_e}, \qquad (2)
```

```math
\widehat{\mathop{\mathrm{Var}}}\,\hat P_c = \sum_s \pi_{cs}^2 \,
\frac{n_{cs}}{n_{cs} - 1}\,
\frac{\sum_{e \in cs} w_e^2 \,\big(\mathbf 1(x_e > q) - \hat p_{cs}\big)^2}{\big(\sum_{e \in cs} w_e\big)^2}. \qquad (3)
```

For unit weights (3) is Cochran's stratified variance $`\sum_s \pi_s^2 \hat p_s (1 - \hat p_s)/(n_s - 1)`$ [1]. For
unequal weights it is the delta-method variance of a self-normalized importance-sampling ratio [4]. The share
$`\hat p_{cs}`$ is a ratio estimator: consistent, with a bias of order $`1/n_{cs}`$ that can take either sign at small
stratum sizes [4].

### The ordinary estimator

When the weights are exact likelihood ratios of the stratum's target law to its proposal (their mean under the
proposal is one), the ordinary mean (`normalization="ordinary"`)

```math
\hat p_{cs} = \frac{1}{n_{cs}} \sum_{e \in cs} t_e, \qquad t_e = w_e \,\mathbf 1(x_e > q), \qquad (4)
```

is unbiased for the stratum's event exceedance, so $`\hat P_c`$ of (2) is unbiased for $`P_c(q)`$. Its variance is the
sample variance of $`t_e`$ over $`n_{cs}`$,

```math
\widehat{\mathop{\mathrm{Var}}}\,\hat P_c = \sum_s \pi_{cs}^2 \,
\frac{\sum_{e \in cs} (t_e - \hat p_{cs})^2}{n_{cs}(n_{cs} - 1)}. \qquad (5)
```

The ordinary estimate is not bounded by one and does not adapt to a constant error in the weights; it needs ratios
that are exact. The self-normalized share needs only relative ratios.

### Plug-in estimate, error and link bias

Both estimators enter the annual curve by the plug-in

```math
\hat P(q) = \sum_c m_c \left[1 - e^{-\lambda_c \hat P_c}\right], \qquad
\widehat{\mathop{\mathrm{Var}}}\,\hat P = \sum_c m_c^2 \,\lambda_c^2 e^{-2\lambda_c \hat P_c}\,
\widehat{\mathop{\mathrm{Var}}}\,\hat P_c, \qquad (6)
```

whose error is the delta method. The link $`g`$ is concave, so $`E\,g(\hat\Lambda) \approx g(\Lambda) - \tfrac12 e^{-\Lambda} \mathop{\mathrm{Var}}\hat\Lambda`$: even unbiased cell estimates give an annual estimate that runs low by

```math
B(q) = \sum_c m_c \,\tfrac12\, e^{-\lambda_c \hat P_c}\, \lambda_c^2 \,\widehat{\mathop{\mathrm{Var}}}\,\hat P_c. \qquad (7)
```

$`B`$ is returned beside every estimate (`plugin_correction`). It is the bias of the concave Poisson link only:

- under the **ordinary** estimator the cell estimates are unbiased, $`B`$ is the leading bias of $`\hat P`$, and
  $`\hat P + B`$ is the second-order corrected estimate;
- under the **self-normalized** estimator the shares carry their own $`O(1/n)`$ ratio bias, which $`B`$ does not
  include and which can be larger and of either sign; $`B`$ then only flags a thin budget and bounds nothing.

Under the annual count law $`B = 0`$.

**Why not year weights.** Laying importance-sampled events into synthetic years gives each year the product of its
events' likelihood ratios, $`W_y = \exp\sum_{e \in y} \ln L_e`$. The log-weights add, so their variance grows with the
number of storms a year (about 36 on a large catalog) and the Kish size of the years falls roughly as
$`e^{-36\mathop{\mathrm{Var}}\ln L}`$. Equation (1) needs no year weight: every event enters through its own cell's
event exceedance.

### Pseudo-years and grouped cells

A quantity drawn once per synthetic year and shared by its events, such as a dam's breach capacity (one capacity
uniform per structure and year [5]), conditions the event law of that year. Inside a water year the layout deals
the events over $`M`$ pseudo-years; each pseudo-year $`k`$ carries one draw $`r_k`$ from the target law of that quantity
(never reweighted) and is a cell of mass $`m_c/M`$ whose events exceed independently given $`(c, r_k)`$. The
pseudo-years of a water year form a group of exchangeable Monte Carlo draws of that cell, so the group's variance is
the spread of its members' annual probabilities,

```math
\widehat{\mathop{\mathrm{Var}}}_{\text{group}} = \Big(\sum_{k} m_k\Big)^2 \frac{\mathop{\mathrm{var}}_{M-1}\{g(\hat\Lambda_k)\}}{M}, \qquad (8)
```

which carries both the per-year draws and the events (`groups` in `estimate_cells`). Cells in one-member groups keep
the delta-method error of (6).

### The Poisson product check

For exact likelihood ratios, the Poisson product estimator is unbiased for $`g(\lambda P_c)`$ [3]. Inside a cell each
stratum's events are permuted, and draw $`j`$ takes the $`j`$-th event of every stratum,
$`Y_j = \sum_s \pi_s w_e \mathbf 1(x_e \gt q)`$, unbiased for $`P_c`$ because the ratios average one under the proposal
(dividing by the sample mean weight would make it a biased ratio estimator). A pseudo-year draws
$`N \sim \mathop{\mathrm{Poisson}}(\lambda)`$ distinct draws and returns $`1 - \prod_{j=1}^{N}(1 - Y_j)`$, whose
expectation is $`1 - E(1 - P_c)^N = 1 - e^{-\lambda P_c}`$. `poisson_product_check` averages it over
$`K = \max(1, \lfloor D/\lambda \rfloor)`$ pseudo-years for a cell of $`D`$ draws, $`K`$ fixed before any count is drawn
(stopping at the first count that no longer fits would favour small counts). Pseudo-years may share draws, which
correlates them but leaves their mean unbiased. Resampling years from the weighted events would only reproduce the
plug-in (the empirical law's annual probability is exactly $`g(\lambda \hat P_c)`$), so it is not a check.

### Effective sizes

`ess_annual` is the number of independent synthetic years whose binomial error equals the estimate's,
$`\hat P(1 - \hat P)/\widehat{\mathop{\mathrm{Var}}}\,\hat P`$: simulation precision, not catalog information and not an
equivalent record length. `ess_event` is the Kish size [2] of the target-measure contributions
$`c_e = m_c \pi_{cs} w_e / \sum_{cs} w`$ of the events above $`q`$. The per-cell and per-stratum weight health is the
[sampling-diagnostics product](sampling-diagnostics.md).

## 2 Numerical implementation

- **Reductions.** The sums of (2) to (5) are `numpy.bincount` reductions over the key $`cS + s`$, one pass per level.
  The self-normalized squared deviations use $`(1 - \hat p)^2 \sum_{\text{hit}} w^2 + \hat p^2 \sum_{\text{miss}} w^2`$;
  the ordinary ones $`\sum t^2 - n \hat p^2`$, floored at zero.
- **Scale invariance.** Under self-normalization each stratum's weights are multiplied by the power of two that brings
  its largest weight into $`[0.5, 1)`$. The rescaling is exact, so the sums, squares and shares keep their bits for
  weights of any ordinary size, and weights far from one (a log-weight shift of several hundred) neither overflow nor
  underflow their squares. The ordinary estimator reads the weights as given.
- **Large rates.** When $`\lambda_c^2`$ overflows, the slope $`e^{-\Lambda}\lambda`$ is formed first; a zero variance
  contributes nothing.
- **Refusals of the estimator.** A positive-mass cell needs events; a positive-mass stratum of a positive-mass cell
  needs at least two events, and under self-normalization a positive weight sum (its variance is otherwise not
  estimable). Weights must be finite and non-negative, cell masses and each row of stratum masses must sum to one
  within $`10^{-12}`$, a rate is required under the Poisson law and refused under the annual law, and group members
  must have equal masses. Every refusal names the offending input.
- **The product check** refuses a cell holding fewer draws per stratum than $`\lambda + 7\sqrt\lambda + 7`$, before any
  count is drawn; a Poisson count above that bound has probability below about $`10^{-12}`$. Its random stream is
  `CellEstimate:PoissonCheck`, a package diagnostic stream, never a recipe stream.
- **Layout** (`lay_cells`). The forcing law must be independent of the record water year. The default
  assignment follows row order. The `stratified_in_probability` rule generates ordered probability slices.
  With multiple pseudo-years in total, `WaterYearCells.Layout` shuffles their indices within each stratum
  using the recipe seed. This keeps event order and forcing draws intact and avoids assigning the lowest
  slices to the first water year. The allocation then proceeds in three steps.
  1. each stratum's rows go to the $`C`$ cells by **largest remainder** of the allocation (equal by
     default; ties go to the lower cell index). Every share must be positive, because every water year carries
     target mass; the allocation sets sampling effort only, and every cell keeps mass $`1/C`$;
  2. inside a cell the rows are dealt **round-robin** over its $`M`$ pseudo-years;
  3. `year_id` becomes $`cM + k`$ and `counts.synthetic_years` becomes $`CM`$; the configuration block
     `water_year_cells` records the water years, $`M`$, the allocation and the rule.

  An `iid-event` recipe is dealt as one stratum (its `stratum_id` names a drawn bin, not a quota); a fixed-quota
  recipe by its `stratum_id`. A recipe already laid over synthetic years whose years only group independent draws
  (an `iid-event` recipe over Poisson years, or `fixed-quota-annual` with one draw of its stratum a row) is re-laid
  with `replace_years=True`. The layout records the old year count and a SHA-256 digest of `year_id`.
  Assign the cells **before** drawing per-year initial conditions or fragility capacities. Reassigning
  years after either step would group events that already carry different shared draws and is refused.
- **Refusals of the layout.** A recipe of several realizations; one already laid over cells; one laid over years
  without `replace_years`, or of another weight scope; Poisson years holding catalog events below the parent
  threshold (they arrive at a separate rate). A declared non-Poisson arrival model cannot be replaced by
  the Poisson link. Every stratum must leave at least two events in each pseudo-year. The layout also checks
  the water years, pseudo-year count and allocation.
- **Initial conditions.** `add_initial_conditions(..., per_year=True)` on a cell-laid recipe defaults `cell_years` to
  the layout's (`cell_years(recipe)`, each water year repeated $`M`$ times) and refuses any other value, and refuses
  `per_year=False`. No `EventDate.Year` uniform is drawn; each event's state day is drawn inside its cell's water
  year exactly as the drawn layout draws it inside the year it picked. Given the drawn layout's years, the two paths
  give identical columns, so the cell path is the per-year law conditioned on the water year. A water-year-coupled
  arrival law draws its own water years and is refused with cells.
- **Estimator inputs** (`cell_inputs`). Every pseudo-year is a cell of mass $`1/(CM)`$, grouped by water year. A
  fixed-quota recipe uses its declared stratum probabilities for both point estimates and water-year
  replicates. For SST parent-event products these are differences of the saved parent probability boundaries.
  The event rate comes from `lambda_basin` or the product's `arrival_rate`. Within each stratum,
  `importance_weighted` uses the full event `weight` under self-normalization.
  For SST this includes the magnitude density correction and the conditional pattern ratio. For rainfall
  frequency it includes the magnitude correction even when the recipe has no `raw_weight` column.
  A pattern ratio alone cannot recover that correction. Ordinary estimation requires an exact likelihood
  ratio for the entire draw and refuses these self-normalized magnitude proposals. An `iid-event` recipe
  has one stratum with weights $`e^{\ell_e}`$ under ordinary estimation. Self-normalization
  subtracts the maximum log weight **within each pseudo-year and stratum**. A very small
  weight in one cell cannot make a different cell disappear. Common scales cancel in the
  Kish effective size. A zero contribution has zero effective size.
- **Post-processor measure.** `WaterYearCells` reads a single `PointEstimate` pass and refuses a pseudo-year count
  other than the recipe's layout. The CLI's `--measure auto` reads the layout and uses `count_law="annual"`
  for annual SST strata and rainfall- or volume-frequency cells. It uses the Poisson law for SST event
  recipes, applying the link separately inside each pseudo-year before averaging. Estimate with the source
  recipe, since routing views can replace weights or year IDs. The Poisson rate is the measure's or the table's
  annualizing rate. The level at an AEP interpolates the curve linearly in the standard Normal quantile of the
  non-exceedance probability. The results writer sets flag 256 (`FLAG_PLUGIN_BIAS`) where the relative correction
  $`B/\hat P`$ exceeds 0.05 (`PLUGIN_BIAS_LIMIT`) and writes `ess_annual` on the `aep-at-level` rows where it is finite.
- **Performance.** The estimator is NumPy only and linear in the events per level; the layout is one pass over the
  rows. The product check loops over cells and is for validation runs only.

## 3 Parameters

| Symbol | Meaning | Valid range | US customary | SI | Argument |
|---|---|---|---|---|---|
| $`\lambda_c`$ | cell event rate | finite, positive; Poisson law only | events/yr | events/yr | `rate` |
| | count law | `"poisson"` (eq. 1) or `"annual"` | — | — | `count_law` |
| | within-stratum estimator | `"self-normalized"` (eqs. 2–3) or `"ordinary"` (eqs. 4–5) | — | — | `normalization` |
| $`w_e`$ | event weights | finite, non-negative | — | — | `weights` |
| $`\pi_{cs}`$ | stratum target masses | rows of shape $`(S,)`$ or $`(C, S)`$ summing to one | — | — | `stratum_masses` |
| $`m_c`$ | cell masses | non-negative, summing to one | — | — | `cell_masses` |
| | Monte Carlo groups of exchangeable cells | equal masses within a group | — | — | `groups` |
| $`x_e`$, $`q`$ | responses and levels (flow) | finite | cfs | m³/s | `values`, `levels` |
| $`x_e`$, $`q`$ | responses and levels (pool elevation) | finite | ft | m | `values`, `levels` |
| $`x_e`$, $`q`$ | responses and levels (basin-average depth) | finite | in | mm | `values`, `levels` |
| $`C`$ | record water years of the layout | distinct integers, at least one | — | — | `water_years` |
| $`M`$ | pseudo-years per water year | integer $`\ge 1`$ | — | — | `pseudo_years` |
| | each cell's share of every stratum | positive, summing to one | — | — | `allocation` |
| | re-lay a recipe already laid over years | `iid-event` or `fixed-quota-annual` only | — | — | `replace_years` |
| | seed of the product check | integer | — | — | `seed` |

The estimate, its standard error and $`B`$ are dimensionless probabilities.

## 4 Assumptions and limitations

- Events are independent given the water year and the per-year draws. Each routed event starts from the year's state
  record, so a breach in one event does not carry to the year's later events; the drawn per-year runs make the same
  assumption, and comparisons between them are like for like.
- The event rate does not depend on the water year. A water-year-coupled arrival law cannot be combined with
  enumerated cells.
- The self-normalized share is biased at order $`1/n`$; equation (7) does not contain that bias. A relative correction
  above 5 % marks a budget too thin at that level under either estimator; only under the ordinary estimator does
  adding $`B`$ correct the estimate.
- The ordinary estimator is unbiased only when the weights are exact likelihood ratios; an error in a ratio's
  normalization biases it in proportion.
- Equation (8) needs at least two pseudo-years per water year; with one, the delta method of (6) applies and the
  per-year draw's own variance is not carried.
- The standard error is simulation error only; it carries no knowledge uncertainty.
- The estimator does not choose the proposal. How events are allocated over cells and strata decides its precision.

### Precision criterion for an importance design

A design is accepted against a plain Monte Carlo reference by two tests. First, agreement: at every reported AEP,
$`|z| = |\hat P_{\mathrm{IS}} - \hat P_{\mathrm{MC}}| / \sqrt{\mathrm{SE}^2_{\mathrm{IS}} + \mathrm{SE}^2_{\mathrm{MC}}} \le 3`$, with the relative plug-in correction of (7) below 5 %. Second, precision against a practical baseline: with no
more routed events than a plain run of 2,000 synthetic years at the record rate (about 20,000 events at ten storms a
year), $`\mathrm{SE}_{\mathrm{IS}} \le \mathrm{SE}_{\mathrm{MC}}(2000)`$ at AEP 0.01 and 0.001, where
$`\mathrm{SE}_{\mathrm{MC}}(Y) = \sqrt{P(1-P)/Y}`$. The ratio against a plain run with ten times the importance run's
events is reported as information, not graded. The precision test is graded at the study's key sites only: the
sub-basin average precipitation, the headwater flows (outflows of sub-basins upstream of any reservoir, reach or
confluence) and the basin outlet flow, each peak and 3-day. Dam pools and other routed or interior flows also depend
on reservoir state, operations and routing, so their standard-error ratios are reported without a grade. A ratio
between 1.0 and 1.25 is reported as similar precision and flagged.

## 5 Validation

| Evidence | Kind | Where |
|---|---|---|
| Hand-computed cell shares, the annual law, the plug-in correction and the delta-method error against their closed forms (rel. $`10^{-13}`$ to $`10^{-15}`$); `ess_annual` = 100 for 101 unit-weight years; `ess_event` the Kish size of the exceeding contributions | closed form | `tests/sampling/test_cells.py` |
| A conditional-Poisson world with exponential responses (known curve): plain cells within 4 SE; importance-weighted and stratified cells over 300 and 200 replicates, z-scores centred within 0.25 / 0.3 with spread within 0.15 / 0.2 of one | known answer, calibration | `tests/sampling/test_cells.py` |
| The corrected estimate removes the plug-in bias over 4,000 replicates (plain bias beyond 3 SE, corrected bias under a third of it) | Monte Carlo | `tests/sampling/test_cells.py` |
| The ordinary share equals the mean weighted indicator with its sample variance; over 4,000 replicates of 25-event cells the ordinary estimate is centred ($`\lvert z \rvert \le 3.5`$) while the self-normalized one shows its ratio bias ($`\lvert z \rvert \gt 5`$ at some level) | closed form, Monte Carlo | `tests/sampling/test_cells.py` |
| Annual failure probability of a case with annual-maximum load GEV(70, 15, 0.05) from Poisson(10) generalized Pareto events and a Normal(140, 30) capacity drawn once a year: exact 0.0522 by quadrature, recovered with capacity pseudo-years within 4 SE; the group error equals the member spread in closed form | known answer | `tests/sampling/test_cells.py` |
| The Poisson product check unbiased where the plug-in is not (3,000 replicates) and under exact ratios 0.2 and 1.8 (20,000 replicates), within 4 SE; refused up front for a cell too small for its rate | Monte Carlo, refusal | `tests/sampling/test_cells.py` |
| Self-normalized estimates unchanged when one cell's weights are scaled by $`10^{-300}`$ to $`10^{300}`$ (rel. $`10^{-12}`$), and bit for bit under a $`2^{40}`$ scaling; finite error and correction at a very large rate; refusals name their input | invariance, edge cases | `tests/sampling/test_cells.py` |
| Strata spread over cells and pseudo-years, largest-remainder allocation (30/60/30), `cell_inputs` masses and groups, fragility uniforms shared within a pseudo-year, layout refusals | regression | `tests/recipe/test_cells.py` |
| The cell path of the initial conditions equal to the drawn per-year path given its years; a cell-laid recipe reads its layout's water years | equality | `tests/recipe/test_cell_initial_conditions.py` |
| Poisson-year and annual-strata parametric recipes re-laid over cells; the re-laid estimate equals $`1 - e^{-\lambda \bar t}`$ of its events (rel. $`10^{-12}`$); refusals of laid recipes and below-threshold catalog events | closed form, regression | `tests/recipe/test_parametric_cells.py` |
| `WaterYearCells` through `assemble` equals the estimator; `ess_annual` and flag 256 on exactly the rows the rule selects; diagnostics product round trip | regression | `tests/postprocess/test_postprocess_cells.py` |
| Site-mixture, Poisson-year and annual-strata recipes assemble to the direct cell estimate in both normalizations (rel. $`10^{-12}`$), within 4 SE of the known answer; refusal of a pseudo-year count other than the layout's | regression, known answer | `tests/postprocess/test_postprocess_importance_cells.py` |

These checks verify the arithmetic and the estimator's statistical calibration on worlds with known answers. They do
not qualify a design's precision on a real basin.

## 6 References

1. W. G. Cochran, *Sampling Techniques*, 3rd ed. New York, NY, USA: Wiley, 1977.
2. L. Kish, *Survey Sampling*. New York, NY, USA: Wiley, 1965.
3. A. Beskos, O. Papaspiliopoulos, G. O. Roberts, and P. Fearnhead, "Exact and computationally efficient
   likelihood-based estimation for discretely observed diffusion processes," *J. R. Stat. Soc. Ser. B Stat.
   Methodol.*, vol. 68, no. 3, pp. 333–382, 2006, doi: 10.1111/j.1467-9868.2006.00552.x.
4. A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013 (importance sampling, its errors and the effective
   sample size).
5. U.S. Army Corps of Engineers, Risk Management Center, "Technical report RMC-TR-2026-02," 2026 (one breach capacity
   per structure and year; importance sampling with the capacity drawn from its target law).
