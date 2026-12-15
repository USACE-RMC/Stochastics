# Initial-condition resampling window

`stochastics.recipe.initial_conditions.add_initial_conditions` gives every storm-transposition event one resampled
date $`D'`$ from a continuous-simulation state record, and reads every initial condition (Deficit and Constant
deficits, Recession baseflows, record-read pool elevations) at $`D'`$ (contracts
[Section 30.11](../contracts.md#3011-coherent-event-dates-and-record-read-initial-conditions)). Its default mode,
`seasonal-kernel`, draws $`D'`$ from an Epanechnikov kernel in day of year whose half-width $`w(d)`$ is derived from the
record's own seasonality, extended here by the seasonal change of the
interannual spread). `date` (a fixed $`\pm 14`$ days) and `season` (the calendar month) remain as sensitivity arms.
Two checks run once per study, never at sampling time: leave-one-year-out cross-validation of $`w`$ and a
storm-antecedent dependence test. The reference page [Initial conditions](../reference/initial-conditions.md)
lists the functions.

## Notation

| Symbol | Meaning |
|---|---|
| $`d`$ | leap-free day-of-year key, $`0, \dots, 364`$ (29 February has the key of 28 February) |
| $`x_y(d)`$ | a wetness index on day $`d`$ of record year $`y`$ |
| $`m(d)`$, $`v(d) = s(d)^2`$ | the index's seasonal mean and interannual variance (standard deviation $`s`$) |
| $`g(d)`$ | the mean gradient $`\lvert m'(d) \rvert / s(d)`$, standard deviations per day |
| $`G(d)`$ | the effective gradient, (6): the mean gradient and the spread curvature together |
| $`\varepsilon`$ | the tolerated fraction of variance change from seasonal mixing (default 0.05) |
| $`w(d)`$, $`h(d)`$ | the half-width of the equivalent uniform window and the Epanechnikov bandwidth, days |

## Mathematical formulation

**One date per event.** Every model state of an event (every `ic__` deficit and baseflow and every `pool__`
elevation) is the state record's row at the event's single resampled date $`D'`$, recorded in `resampled_date`; the
window only chooses $`D'`$, never a date per state. The cross-site and cross-state dependence of the continuous
simulation is therefore carried into every event unchanged. This holds for the pools too, although they take no
part in setting the window (below).

**Wetness indices.** Each state column belongs to one group: deficits (`InitialDeficit`), baseflows
(`InitialDischarge`) or pools (kind `record`). The window is set by the deficit and baseflow indices, $`k \in`$
{deficit, baseflow} (`groups=`, default `DEFAULT_GROUPS`); the pools take no part in it. A pool's anomaly persists
over months, so a window of two to six weeks barely changes the pool law it pools: its seasonal mean and spread move
little within the window, and the pool's sampling noise is that of its few independent anomalies, not of the days
the window adds. A pool index would only tighten the window where the soil and baseflow states, which change within
weeks, do not need it. The pools ride along on the shared date: every `pool__` value is read at the same $`D'`$ as the
deficits and baseflows, so each event keeps the record's joint state. `groups=("deficit", "baseflow", "pool")`
adds the pool index, as a sensitivity only. A column of the window's groups is replaced by its normal scores over the
record's complete days,

```math
z_t = \Phi^{-1}\!\left(\frac{r_t}{n + 1}\right), \qquad (1)
```

$`r_t`$ the average-tie rank of day $`t`$ among the $`n`$ complete days ($`\Phi^{-1}`$ = Numerics `Normal.StandardZ`), and
a group's index is the weighted mean of its columns' scores, deficits negated so that wet is positive. The index is
invariant to each column's units and to any strictly increasing transform of it. The weights are supplied per column
(`weights=`, with their source stated in `weights_source=`; a weight on a column outside the window's groups is
refused); the Trinity run weights each sub-basin's deficit and baseflow by its area
(`scripts/ic_window/run_ic_window.py`; its `--pool-index` sensitivity weights each reservoir's pool by its storage
between its normal pool and its top of dam), and the package API stays model-agnostic.

*Deviation from the review: whole-record ranks.* The review standardizes each column per day of year. Here the
ranks in (1) are taken over the whole record. A per-day-of-year standardization would set every day's mean to zero
and its variance to one, so $`m'(d) = 0`$ and $`s'(d) = 0`$ identically and the rule (6) would see no seasonality at all:
the seasonal mean and spread are exactly what the window must measure. Whole-record scores keep both and still make
the index unit-free.

**Seasonal moments.** The per-day mean $`\bar x(d)`$ and the interannual variance $`\bar v(d)`$ (ddof 1) over the record
years are fitted on the 365-day circle by harmonic series, $`\phi_d = 2\pi d / 365`$, of $`K_m`$ harmonics for the
mean and $`K_v`$ for the variance:

```math
\hat m(d) = a_0 + \sum_{j=1}^{K_m} \big(a_j \cos j\phi_d + b_j \sin j\phi_d\big), \quad
a_j = \frac{2}{365}\sum_{d} \bar x(d) \cos j\phi_d, \quad b_j = \frac{2}{365}\sum_{d} \bar x(d) \sin j\phi_d, \qquad (2)
```

and $`\hat v(d)`$ likewise from $`\bar v(d)`$ with $`K_v`$ harmonics. On 365 equally spaced points the harmonics are
orthogonal, so (2) is the least-squares fit (exactly rounded sums). $`K_m = 4`$ (`harmonics=`) and $`K_v = 2`$
(`variance_harmonics=`); the run script reports $`K_m = 5`$ and $`6`$ and $`K_v = 4`$ as sensitivities, and no
information criterion chooses them. $`m'`$, $`v'`$ and $`v''`$ are the analytic derivatives of the fitted series.

*Why the variance takes fewer harmonics.* The rule (6) reads the mean's first derivative but the variance's second,
and harmonic $`j`$ enters $`v''`$ with the factor $`j^2\omega^2`$. The per-day interannual variances carry a sampling
error of relative standard deviation about $`\sqrt{2/(Y - 1)}`$ for $`Y`$ years (26 % over 30 years), spread evenly over
the harmonics, so a fourth variance harmonic weighs that noise sixteen times as heavily as the first. On a
stationary 30-year synthetic record $`K_v = 4`$ narrowed $`w`$ to as little as 33 days (median 44.9) where the exact
answer is 45; with $`K_v = 2`$ the window is 45 on every day. Two harmonics hold an annual and a semi-annual cycle of
the spread, which is the seasonal structure the curvature term is meant to see.

**The distortion of a pooled window.** A uniform window of half-width $`w`$ around day $`d`$ pools record days whose
index law has mean $`m(d + x)`$ and variance $`v(d + x)`$, $`x \sim U(-w, w)`$. The pooled sample is a mixture over $`x`$,
and by the law of total variance its variance is exactly

```math
V_w(d) = \mathbb{E}_x\!\left[v(d + x)\right] + \mathop{\mathrm{Var}}_x\!\left[m(d + x)\right]. \qquad (3)
```

For smooth $`m`$ and $`v`$, Taylor expansion about $`d`$ with the window's moments $`\mathbb{E}[x] = \mathbb{E}[x^3] = 0`$
and $`\mathbb{E}[x^2] = w^2/3`$ gives $`\mathbb{E}_x[v(d + x)] = v + v''\,w^2/6 + O(w^4)`$ and
$`\mathop{\mathrm{Var}}_x[m(d + x)] = m'^2\,w^2/3 + O(w^4)`$, so the change of the variance against the target day's is

```math
V_w(d) - v(d) = \frac{w^2}{3}\left(m'(d)^2 + \frac{v''(d)}{2}\right) + O(w^4), \qquad
\frac{v''}{2} = s\,s'' + s'^2. \qquad (4)
```

The first term is the review's mean-gradient term; the second is the seasonal change of the interannual spread
($`s s'' w^2/3 + s'^2 w^2/3`$). The curvature term can be negative (around a seasonal maximum of the spread the
neighbouring days are tighter) and can then cancel the mean term while the pooled law is still distorted (the right
variance from the wrong mixture). The rule therefore bounds the magnitudes, a deliberate conservative choice: the
signed form would widen the window exactly where a narrowing spread meets a moving mean, and a window wider than
the true change allows would go unflagged there,

```math
\lvert V_w(d) - v(d) \rvert \le \frac{w^2}{3}\left(m'^2 + \frac{\lvert v'' \rvert}{2}\right) + O(w^4)
\;\le\; \varepsilon\, v(d). \qquad (5)
```

**The half-width rule.** Solving (5) at equality,

```math
G_k(d) = \sqrt{\frac{m_k'(d)^2}{v_k(d)} + \frac{\lvert v_k''(d) \rvert}{2\,v_k(d)}}, \qquad
w_k(d) = \frac{\sqrt{3\varepsilon}}{G_k(d)}, \qquad
w(d) = \mathop{\mathrm{clamp}}\Big(\min_k w_k(d),\ w_{\min},\ w_{\max}\Big), \qquad (6)
```

$`w_{\min} = 7`$, $`w_{\max} = 45`$ days, $`\varepsilon = 0.05`$; $`G = 0`$ gives $`w_{\max}`$, a non-positive fitted variance
$`w_{\min}`$. With a constant spread $`G = g = \lvert m' \rvert / s`$, the review's rule. The fastest-changing of the
deficit and baseflow indices sets the window. $`w(d)`$ is then smoothed by a centred circular 15-day running mean and rounded to 0.001 day.

*Assumptions of (4) to (6).* $`m`$ and $`v`$ are twice differentiable and change slowly over the window (the uniform
window's fourth-order terms are $`v'''' w^4/120 + m''^2 w^4/45 + m' m''' w^4/15`$, small while $`w`$ is small against the
harmonic period over $`2\pi`$); the window weights its offsets equally (or as the kernel (8) does) and every year
equally; only the variance of the pooled law is controlled, not its higher moments or the sampling noise a wider
window removes (Check B measures both); and the fitted $`\hat v`$, $`\hat v''`$ stand for the true ones, so the curvature
term carries the sampling noise of the per-day variances (see the limitations). For the constant-mean case
$`s = s_0(1 + a\sin\phi)`$ the test suite recovers (6) at $`10^{-9}`$, and quadrature of (3) at the derived $`w`$ departs
from $`v`$ by between 0.93 and 1.01 of $`\varepsilon v`$ for both windows over the days inside the bounds.

**The kernel.** The Epanechnikov kernel on $`[-h, h]`$ has variance $`h^2/5`$; a uniform window on $`[-w, w]`$ has
$`w^2/3`$. Both terms of (4) depend on the window only through $`\mathbb{E}[x^2]`$, so the kernel gives the same
second-order distortion at

```math
h(d) = \sqrt{5/3}\; w(d) \approx 1.29\, w(d) \qquad (7)
```

(the fourth moments differ: $`w^4/5`$ for the uniform window, $`3h^4/35 = 5w^4/21`$ for the kernel). The day offset $`X`$
is rounded to the nearest day; with $`F(t) = (2 + 3t - t^3)/4`$ on $`[-1, 1]`$ (the Beta(2, 2) CDF at $`(t + 1)/2`$,
evaluated by Numerics `BetaDistribution.CDF`),

```math
P(k) = F\!\left(\frac{k + 1/2}{h}\right) - F\!\left(\frac{k - 1/2}{h}\right), \qquad k = 0, \pm 1, \dots \qquad (8)
```

A complete record day at circular offset $`k`$ from the storm's key carries $`P(k)/n_k`$, $`n_k`$ the number of complete
days with that key, renormalized over the offsets that hold a complete day. The offset therefore follows the kernel
and the year is uniform; 29 February shares the cell of 28 February.

**Sampling.** The candidates are sorted by date and the event's uniform $`u`$ from the stream `EventDate.Window`
picks the first candidate whose cumulative probability exceeds $`u \sum P`$. The stream, its layout and its
consumption are those of the `date` and `season` modes, so no other stream moves.

## Numerical implementation

- The rule (6) is evaluated once per study on 365 days from the harmonic coefficients (exactly rounded sums); the
  curvature adds one more harmonic sum per index. Deriving the window takes about 1.0 s on the Trinity 2026 record
  (85 columns, 16,437 days; the pools are no longer ranked) and 0.5 s on the T10 benchmark's 91-column synthetic
  record.
- The per-day offset table (8) is built once per window, in one Numerics call (365 rows, about 0.01 s once the runtime
  has started). Sampling is one `searchsorted` per storm over its candidates; per-event work is a gather. On 20,000
  events of the T10 benchmark `add_initial_conditions` takes 0.2 s in every mode (window supplied).
- **Why not Numerics `KernelDensity`.** A one-point `KernelDensity([0], Epanechnikov, h)` is degenerate with its
  default `BoundedByData = true` (`InverseCDF` returns NaN). With it off, its CDF is a 1000-bin table over
  $`[-3h, 3h]`$ that puts each bin's cumulative mass at the bin midpoint (median $`-3h/1000`$), and it returns NaN on
  part of the flat top ($`h \le x \lt 3h`$). The Beta(2, 2) form is the same law, exact. A test pins the agreement within the table's resolution.
- Rounding $`w(d)`$ to 0.001 day keeps the recorded table and its picks stable across platforms, whose transcendental
  functions may differ in the last bit.

## Parameters

| Parameter | Meaning | Default | Range |
|---|---|---|---|
| `epsilon` | tolerated variance change | 0.05 | $`\gt 0`$ |
| `harmonics` | harmonic count $`K_m`$ of the mean fits | 4 | 1 to 182 |
| `variance_harmonics` | harmonic count $`K_v`$ of the variance fits | 2 | 1 to 182 |
| `groups` | the indices that set the window | deficit, baseflow | `INDEX_GROUPS` names |
| `w_min`, `w_max` | half-width bounds, days | 7, 45 | $`0 \lt w_{\min} \le w_{\max} \le 182`$ |
| `smoothing_days` | circular running mean, days | 15 | odd, $`\ge 1`$ |
| `weights` | per-column weight within its group (sub-basin area), columns of `groups` only | 1 | $`\gt 0`$ |
| `weights_source` | the stated source of the weights (provenance, hashed) | `""` | one line |

The window is unit-free: (1) makes it independent of the unit system.

## Recipe record

`configuration.event_dependence.window` holds the kind `seasonal-kernel`, the format `stochastics.ic-window/1.2`,
the kernel, the factor (7), the settings, the mean and variance harmonic counts (`harmonic_setting`,
`variance_harmonic_setting`) and the counts used per index, the window groups, the 365 half-widths, the state
record's fingerprint, the SHA-256 of the weights, the weights' source and the window fingerprint, the SHA-256 of the
canonical JSON of its inputs (format `stochastics.ic-window/1.2`, the record fingerprint, $`\varepsilon`$, bounds,
smoothing, both harmonic counts, the groups, the weights and their source). `SeasonalKernelWindow.from_document`
rebuilds the window from the block and its weights and refuses a block whose fingerprint does not reproduce or whose
format is not 1.2 (a 1.0 block was derived under the mean-gradient rule, a 1.1 block with $`K_v = 4`$ and the pool
index; their recipes still replay from their event columns).

## Check B: leave-one-year-out cross-validation

For each index (the window's groups by default; `groups=` adds the pool as a sensitivity), each candidate
$`w \in \{7, \dots, 45\}`$ and each target day $`t_0`$ (keys divisible by 5, every year),
the predictive ensemble is the index on the days inside the kernel (8) of bandwidth (7) around $`t_0`$'s key, weighted
as the sampler weights them, **leaving out every day within 182 days of $`t_0`$** (the held-out year is centred on the
target, so no member shares its persistence). The score is the CRPS of the weighted ensemble (Gneiting and Raftery
2007),

```math
\mathrm{CRPS}(F, y) = \sum_i p_i \lvert x_i - y \rvert - \sum_i p_i x_i \,(P_{i-1} + P_i - 1), \qquad (9)
```

on the members sorted ascending with cumulative probabilities $`P_i`$. The mean over a season block (DJF, MAM, JJA,
SON) gives one curve per index and block; its minimizer $`w_{cv}`$ is set beside the window's $`w(d)`$ over the block and
translated into $`\varepsilon_{cv} = \varepsilon\,(w_{cv} / \mathop{\mathrm{median}} w_k)^2`$. The recommended
calibration is the median $`\varepsilon_{cv}`$ over the index-blocks whose optimum and $`w_k`$ median both lie inside
their bounds.

## Check D: storm-antecedent dependence

Kendall's $`\tau_b`$ between the catalog storms' depths and the index on the day before each storm date in the storm's
own year, against a null in which each storm's index is read on a uniformly drawn day within $`\pm 14`$ days of the
same day of year in another year (more than 182 days away), 10,000 times (stream `ICDependence.Null`, PCG64). The
null keeps the season, so the test isolates within-season, own-year dependence. The p-value is two-sided about the
null mean. $`\tau_b`$ is the pair count of Numerics `Correlation.KendallsTau` (observed) and its $`O(n \log n)`$ Knight
(1966) form (the resamplings), which reaches the same integer counts and so the same bits.

## Assumptions and limitations

- The rule (6) controls the second-order variance change only; it ignores the change of the distribution's shape and
  the sampling noise that a wider window removes. Check B measures both.
- The curvature term reads the second derivative of a fitted variance, which carries the sampling noise of the
  per-day interannual variances amplified by $`j^2\omega^2`$ in harmonic $`j`$; $`K_v = 2`$ keeps it below the bounds on
  a stationary 30-year record, and a seasonal spread change sharper than a semi-annual cycle is smoothed away.
- The window ignores the persistence time of the states. For that reason the pools, whose anomalies persist for
  months and whose B curves are flat, take no part in it; they are read at the shared date.
- $`D'`$ stays independent of the storm's own year unless Check D rejects; for a transposed storm the own-year state
  is a regional proxy.

## Validation

`tests/recipe/test_seasonal_window.py`: the analytic half-width of a sine mean with a constant spread at $`10^{-9}`$;
the analytic curvature half-width of a constant mean with a sinusoidal spread at $`10^{-9}`$; the quadrature sum of
both terms for a sine mean with a sine spread at $`10^{-9}`$; the exact pooled variance (3) at the derived $`w`$ within
0.93 to 1.01 of $`\varepsilon v`$ for the uniform window and its Epanechnikov equivalent; exact harmonic fits and
their first two derivatives in their span; a third variance harmonic left out by $`K_v = 2`$ and kept by $`K_v = 4`$
at $`10^{-9}`$; $`K_m = 4`$ and $`K_v = 2`$ by default, both overridable, and the refusal of the former `"bic"` setting;
a pool column that moves no half-width, the pool index added only by `groups=`, and pool states read at the shared
date; the
constant-mean and $`\varepsilon`$ limits; invariance to units and monotone transforms; the circular smoothing; the cell
masses (8) against the closed form at $`10^{-15}`$; a KS test of 200,000 sampled offsets against (8) and a chi-square
test of the years; the year-end wrap and 29 February; the stream's picks in both layouts; every state of every event
equal to the one record row `resampled_date` names, in all three modes and both layouts; the recipe block, its
weights' source, its fingerprint and the refusal of 1.0 and 1.1 blocks. `tests/recipe/test_ic_diagnostics.py`: (9)
against its double-sum form at $`10^{-12}`$, the held-out-year audit, flat curves and $`w = 45`$ on every day for a
stationary record, the window's groups scored by default, narrow optima for a
steep one, both $`\tau_b`$ forms against Numerics bit for bit, the Type-I rate under independence and power that grows
with dependence.

## References

- Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of
  the American Statistical Association* 102(477):359-378.
- Knight, W. R. (1966). A computer method for calculating Kendall's tau with ungrouped data. *Journal of the
  American Statistical Association* 61(314):436-439.
- Lall, U., and Sharma, A. (1996). A nearest neighbor bootstrap for resampling hydrologic time series. *Water
  Resources Research* 32(3):679-693.
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman and Hall (the
  Epanechnikov kernel and its variance).


### Unit and sampling-seed provenance

The state record and recipe must use the same unit system. When model declarations are supplied, each selected
column must match their kind and units; mismatches are refused before sampling. Convert records explicitly first.
The actual initial-condition master seed, derived `EventDate.Window` seed and stream layout are stored in
`configuration.event_dependence.seed`, including an explicit `master_seed` override. The recipe's global forcing
seed stays unchanged: overriding this one stream does not relabel the forcing draws already in the recipe.
