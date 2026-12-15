# Date-index chains

`stochastics.chains.DateIndexChainSampler` resamples an observed record by emitting **indices into it**, never
values. One chain gathers every series of a site set (precipitation at every sub-basin, temperature, tributary
inflows), so the spatial and cross-variable dependence of the record is kept by construction; the temporal
dependence is kept up to the block or the nearest-neighbour step. Chains serve continuous meteorologic
resampling, nonparametric inflow-record events, seasonal secondary sources and record knowledge uncertainty. The
API, the refusals and the full test list are on [Date-index chains](../reference/chains.md); the
[chain records guide](../guides/chain-records.md) runs an example.

## Mathematical formulation

**Record.** Steps $`t = 0, \dots, N - 1`$ at a regular spacing $`\Delta t`$, with calendar dates, a validity mask and,
for nearest-neighbour chains, a feature vector $`\mathbf x_t \in \mathbb R^d`$.

**Season pools.** A season key $`\kappa(t)`$ is the calendar month (twelve keys) or the leap-free day of year
(365 keys, 29 February mapped to 28 February), on a circle of $`C`$ keys with distance
$`\delta(a, b) = \min(|a - b|, C - |a - b|)`$. The pool of a target date $`\tau`$ with half-width $`h`$ is

```math
\mathcal P(\tau) = \{\, t : \delta(\kappa(t), \kappa(\tau)) \le h \,\}, \qquad (1)
```

restricted further by each method (a block start needs $`L_b`$ consecutive valid steps, a nearest-neighbour state
a valid successor). Under `season_anchor="position"` the pool is re-evaluated at each block start or step from
$`\tau_k = \tau_0 + k\,\Delta t`$; under `"event"` the pool of $`\tau_0`$ holds for the whole chain.

On a sub-daily record whose step $`\Delta t`$ divides a day into $`P`$ steps, the key also carries the step of the day
$`\phi(t) = \lfloor (t \bmod 1\,\text{day}) / \Delta t \rfloor`$, and the pool keeps the target's phase:
$`\mathcal P(\tau) = \{\, t : \delta(\kappa(t), \kappa(\tau)) \le h,\ \phi(t) = \phi(\tau) \,\}`$. Every block start,
restart, nearest-neighbour candidate and variant block therefore lies at the time of day of the date it stands in
for, and the diurnal cycle never shifts at a seam. A target date must lie on the record's step-of-day grid; a
sub-daily step that does not divide a day is refused. Records of a day or longer have $`P = 1`$ and are unchanged.

A pick from a pool of $`n`$ candidates with uniform $`u`$ is $`\min(\lfloor u n \rfloor, n - 1)`$ (or the twin of
.NET `Next(n)` when a Mersenne Twister is passed).

**Block bootstrap** (Künsch 1989). Chain steps $`kL_b, \dots, kL_b + L_b - 1`$ copy a block whose start $`s_k`$ is
drawn from the admissible starts of the pool at $`\tau_{kL_b}`$:

```math
i_{kL_b + l} = s_k + l, \qquad 0 \le l < L_b, \qquad (2)
```

the last block truncated at the horizon $`L`$; $`\lceil L / L_b \rceil`$ draws.

**Stationary bootstrap** (Politis and Romano 1994). With $`q = 1 / \bar L`$ for a mean block length $`\bar L`$, the
first index is a pool pick and every later step consumes a restart uniform $`u_k`$ and a start uniform $`w_k`$:

```math
i_k = \begin{cases} \text{pick}\big(\mathcal P(\tau_k), w_k\big) & u_k < q \text{ or } i_{k-1} + 1 \text{ is off the record or invalid}
\\ i_{k-1} + 1 & \text{otherwise,} \end{cases} \qquad (3)
```

so block lengths are geometric with mean $`\bar L`$; $`1 + 2(L - 1)`$ draws. Only an unconditioned chain
(`SeasonWindow.none()`) may wrap circularly.

**Nearest-neighbour bootstrap** (Lall and Sharma 1996). From the current state $`i_k`$ the candidates are the pool
states with a valid successor, ranked by the weighted standardized distance

```math
d^2(t, i_k) = \sum_{m=1}^{d} c_m \,(x_{t,m} - x_{i_k,m})^2, \qquad c_m = \frac{\omega_m}{\sigma_m^2}, \qquad (4)
```

$`\sigma_m`$ the sample standard deviation of feature $`m`$ over the season key's pool ($`c_m = 0`$ for a feature
constant over the pool, or a pool of fewer than two steps). With $`k_n = \lfloor 0.5 + \sqrt{|C|} \rfloor`$
neighbours (unless given), the neighbour of rank $`r`$ is chosen with the kernel probability

```math
P(r) = \frac{1/r}{\sum_{q=1}^{k_n} 1/q}, \qquad (5)
```

the mass of a group of tied distances shared equally by its members (`ties="share"`, the default; the group at
the $`k_n`$-th distance includes every candidate at that distance), and the next state is that neighbour's
successor: $`i_{k+1} = t^\ast + 1`$. $`L`$ draws. `kernel="uniform"` picks one of the $`k_n`$ nearest with equal
probability.

**Record variants.** A variant keeps the record's date axis: at each position $`p = 0, L_v, 2L_v, \dots`$ it places a
block of $`L_v`$ steps starting in the pool of $`p`$'s own season, giving an index map $`v`$. Inner chains index the
variant's positions, so the record step of chain step $`k`$ is $`v[i_k]`$.

**Gather.** Every series $`y^{(s)}`$ of the site set is read by the same chain, $`\tilde y^{(s)}_k = y^{(s)}[i_k]`$
(or $`y^{(s)}[v[i_k]]`$ on a variant).

**Automatic block length** (Politis and White 2004; Patton, Politis and White 2009). `optimal_block_length`
reports the stationary-bootstrap mean block length and the circular-block length that minimize the asymptotic
mean squared error of the bootstrap variance of the sample mean, with the flat-top lag window's bandwidth taken
from the first run of $`K_N = \max(5, \lceil \sqrt{\log_{10} n} \rceil)`$ autocorrelations inside
$`\pm 2 \sqrt{\log_{10} n / n}`$. The selection is reported, never applied silently.

## Numerical implementation

- Draw counts are fixed per step, so every chain is prefix-consistent: a longer horizon extends a shorter one
  step for step, and a chain does not depend on the record values it gathers (except through kNN distances).
- Distances (4) are summed feature by feature in feature order from a zero accumulator; kernel tables (5) are
  cumulative sums in rank order. Batches of chains are bit-identical to the serial calls.
- `chain_generator(master_seed, role)` seeds the `Chain:<role>` stream; a variant uses `Chain:<role>.Variant`.


## Parameters

| Symbol or argument | Meaning | Range | Units |
|---|---|---|---|
| $`\Delta t`$ (`step_hours`) | record and model step | positive, exact | h |
| $`h`$ | season half-width | 0 to 182 days or 0 to 5 months | days or months |
| $`L`$ | horizon | positive | steps |
| $`L_b`$, $`L_v`$ | block and variant block length | 1 to $`N`$ | steps |
| $`\bar L`$ | mean stationary block length | $`\ge 1`$ | steps |
| $`\mathbf x_t`$, $`\omega_m`$ | kNN features and their weights | finite at valid steps; $`\omega_m \gt 0`$ | the features' own units (standardized by $`\sigma_m`$) |
| $`k_n`$ | neighbours | positive, at most the pool | count |

## Assumptions and limitations

- The record is stationary within a season window; climate trends and low-frequency variability longer than a
  block are not represented beyond what the record holds.
- A chain can only revisit observed states: it cannot produce a value outside the record, so the tails of a
  short record bound the extremes of the resampled series.
- The block methods break dependence at block joins; the nearest-neighbour method keeps lag-one dependence on the
  chosen features only.
- The holder regrids every series onto the model step before building the record.

## Verification

| Evidence | Kind | Where |
|---|---|---|
| Deltares `weathergenr` rank draw: kNN chains draw for draw (2,195 draws); `NPRED::knn` lag-one chains draw for draw (1,200 draws) and its tie rule | numerical verification against independent implementations | `tests/chains/test_benchmarks.py` |
| R `boot::tsboot`, `tseries::tsbootstrap`, Python `arch.bootstrap`: stationary and moving-block replicate statistics (KS p > 0.01, means within five standard errors) | numerical verification (statistical agreement) | `tests/chains/test_benchmarks.py` |
| R `np::b.star` and `arch` Politis-White block lengths on seven series, 1e-10 relative | numerical verification | `tests/chains/test_benchmarks.py` |
| Closed-form kernel probabilities, geometric block lengths, the shared-chain cross-correlation | numerical verification | `tests/chains/test_statistics.py` |

**Scientific validation of resampled records for flood frequency is unqualified.**

## References

- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
  Statistics*, 17(3), 1217-1241.
- Politis, D. N., and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical
  Association*, 89(428), 1303-1313.
- Lall, U., and Sharma, A. (1996). A nearest neighbor bootstrap for resampling hydrologic time series. *Water
  Resources Research*, 32(3), 679-693.
- Rajagopalan, B., and Lall, U. (1999). A k-nearest-neighbor simulator for daily precipitation and other weather
  variables. *Water Resources Research*, 35(10), 3089-3101.
- Politis, D. N., and White, H. (2004). Automatic block-length selection for the dependent bootstrap.
  *Econometric Reviews*, 23(1), 53-70; Patton, A., Politis, D. N., and White, H. (2009). Correction.
  *Econometric Reviews*, 28(4), 372-375.
