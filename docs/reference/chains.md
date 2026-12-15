# Date-index chains

The formulation, its assumptions and the verification record are on the technical reference page [Date-index chains](../technical-reference/date-index-chains.md).

`stochastics.chains` is the date-index chain sampler. It
emits **indices into a record**, never values: one chain gathers every series of a site set
(precipitation at every sub-basin, temperature, tributary inflows) and so keeps their spatial and
cross-variable dependence by construction. It serves continuous meteorologic resampling over
multi-year horizons, nonparametric inflow-record events, seasonal secondary sources and record
knowledge uncertainty.

<!-- snippet: setup
import numpy as np
rng = np.random.default_rng(1)
calendar_ticks = 627_666_624_000_000_000 + np.arange(20 * 365, dtype=np.int64) * 864_000_000_000   # 1990-01-01 onward
valid = np.ones(calendar_ticks.size, dtype=bool)
valid[400:410] = False
basin_rain = np.where(rng.random(calendar_ticks.size) < 0.3, rng.gamma(0.7, 8.0, calendar_ticks.size), 0.0)
basin_temp = 12.0 + 10.0 * np.sin(2 * np.pi * np.arange(calendar_ticks.size) / 365.25)
subbasin_rain = np.column_stack([basin_rain, 0.8 * basin_rain])
temperature = basin_temp
basin_rain_daily = basin_rain
start_ticks = int(calendar_ticks[365 * 5])
master_seed, horizon = 2026, 365
-->

```python
import numpy as np
from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, chain_generator, gather

# a daily record on the model step: naive .NET ticks, a gap mask, kNN features
record = ChainRecord(calendar_ticks, 24.0, valid=valid, features=np.column_stack([basin_rain, basin_temp]))
sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15), season_anchor="position")

chain = sampler.knn(start_ticks, 45 * 365, chain_generator(master_seed, "met"))      # Lall-Sharma kNN
values = gather(chain, {"rain": subbasin_rain, "temperature": temperature})          # one chain, every site
```

## The record

A `ChainRecord` holds what a chain decision needs and nothing more: `calendar_ticks` (naive-UTC
.NET ticks of every step, strictly increasing at exactly `step_hours`), `valid` (false at gaps) and,
for kNN, `features` (`(N, d)` state variables) with optional `feature_weights`. Its `fingerprint` is
the SHA-256 of the little-endian `int64` calendar, one validity byte per step and the little-endian
`float64` features in row-major order, invalid rows written as the canonical quiet NaN
`0x7FF8000000000000`. The holder regrids its series onto the model step before building the
record; the chain needs only the resulting calendar. The [record readers](records.md) build records
from AORC basin series (the default for any basin), USGS NWIS, GHCN-Daily and CSV files, each regridded
onto its own regular calendar, and align several of them for one shared chain.

## Season windows

Record steps and target dates meet through a season key on a circle (equation 10.1): the calendar
month (twelve keys) or the leap-free day of year (365 keys, 29 February mapped to 28 February).

| Window | Pool of target date τ | Recommended use |
|---|---|---|
| `SeasonWindow.day_of_year(w)` | steps within `w` days of τ on the 365-day circle | daily and continuous horizons, `w = 15` |
| `SeasonWindow.month(m)` | steps within `m` months of τ on the circle of twelve | event windows, `m = 1`; month pools |
| `SeasonWindow.none()` | every step | non-seasonal resampling, the circular stationary bootstrap |

Each method restricts the pool further: a block start needs `L_b` consecutive valid steps, a kNN
state a valid successor, a stationary start a valid step. `season_anchor="position"` re-evaluates
the pool at each block start or step from τ_k = τ_0 + kΔt (a kNN step k draws its candidates from the pool of
τ_(k−1), the target date of the current state); `"event"` keeps the pool of τ_0 for the whole chain.
`variant_map` ignores the anchor: it always uses the pool of each record position's own date.

On a sub-daily record (a step that divides a day, such as 1, 3 or 6 hours) every pool is also split by
step of the day: a block start, a stationary restart, a kNN candidate and a record-variant block start lie at the
same time of day as the target date they stand in for, so the diurnal phase never shifts at a seam. The target
dates must then lie on the record's step-of-day grid (a whole number of steps from a record step); a start off that
grid is refused, and so is a sub-daily step that does not divide a day. `sampler.steps_per_day` is the number of
phases (1 on a record of a day or longer), and `sampler.pool(key, min_run=1, phase=None)` returns the pool of one
season key at one step of the day (`phase` in `[0, steps_per_day)`, step `h` lying `h` steps into the day), or at
every step of the day when `phase` is None. Records of a day or longer are unchanged.

## Methods and defaults

| Method | Algorithm | Draws |
|---|---|---|
| `block(start, L, L_b, draws)` | Künsch block bootstrap: a pool start at every multiple of `L_b`, the block's consecutive steps, the last block truncated | ⌈L / L_b⌉ |
| `stationary(start, L, 1/p, draws, circular=False)` | Politis-Romano: geometric block lengths with mean 1/p; per step a restart uniform (restart when `u < p`) and a start pick, both always consumed; a continuation off the record or into a gap forces a restart; only an unconditioned chain may wrap | 1 + 2(L − 1) |
| `knn(start, L, draws, k=None, kernel="lall-sharma", ties=None)` | Lall-Sharma successor chain: candidates ranked by the weighted standardized Euclidean distance over the pool (σ_m the sample standard deviation by RMC.Numerics over the kNN pool of the season key, the steps with a valid successor; a feature that is constant over the pool, or a pool of fewer than two steps, gets coefficient 0 and is ignored), `k_n = max(1, round(√|C|))` computed as `⌊0.5 + √|C|⌋` (the NPRED and weathergenr rule) unless given, rank `r` with probability `(1/r) / Σ 1/q`, the mass of tied distances shared equally by the tied candidates, next state = successor of the chosen neighbour | L |
| `variant_map(L_b, draws)` | record variant: at each record position `p = 0, L_b, ...` a block from the pool of `p`'s season, keeping the record's date axis | ⌈N / L_b⌉ |
| `batch(method, starts, L, draws=... or seeds=...)` | many chains of `block`, `stationary` or `knn` (the `METHODS`), bit-identical to the serial calls; `draws` is one row of uniforms per start, `seeds` one `MersenneTwister(seed)` per start | per chain |

`draws` is a `stochastics.random.MersenneTwister` (integer picks through the twin of `Next(n)`,
uniforms through `NextDouble`; `chain_generator(master_seed, role)` seeds the `Chain:<role>` stream
through the FNV-1a funnel) or an array of uniforms on [0, 1) (a pick from a pool of `n` is
`min(floor(u n), n − 1)`). The fixed draw counts make every chain **prefix-consistent**: a longer
horizon extends a shorter one step for step.

`kernel="uniform"` picks one of the `k_n` nearest candidates with equal probability through one integer
pick `Next(k_n)`; it ranks by the standardized distance and uses the `⌊0.5 + √|C|⌋` default. The
Lall-Sharma kernel is the default. Ties: by default (`ties="share"` under
the Lall-Sharma kernel) the kernel mass of each group of equal distances is spread equally over the
group, the group at the `k_n`-th distance including every candidate at that distance, so tied states
such as dry days under a precipitation-only feature carry no preference for early record steps.
`ties="index"` ranks equal distances by record index; it is the only rule of the uniform kernel.

## Record variants and composition

A variant keeps the original date axis, so chains on it index positions. `chain_generator(master_seed, "met",
variant=True)` seeds the stream `Chain:met.Variant`:

```python
variant = sampler.variant_map(365, chain_generator(master_seed, "met", variant=True))
inner = sampler.on_variant(variant).knn(start_ticks, horizon, chain_generator(master_seed, "met"))
values = gather(inner, subbasin_rain, variant=variant)   # subbasin_rain[variant[inner.indices]]
```

## Automatic block length

`optimal_block_length(series)` reports the Politis-White block lengths of a series (Politis and White
2004, with the stationary-bootstrap correction of Patton, Politis and White 2009): `stationary`, the mean
block length that minimizes the asymptotic mean squared error of the stationary bootstrap's variance of
the sample mean, and `circular`, the block length of the circular block bootstrap. The flat-top lag
window's bandwidth comes from the first run of `K_N = max(5, ⌈√log10 n⌉)` insignificant
autocorrelations (bound `2 √(log10 n / n)`), with the caps `m_max = ⌈√n⌉ + K_N` and
`⌈min(3√n, n/3)⌉`. The selection is reported, never applied silently: pass it on yourself, raised to at
least 1.

```python
from stochastics.chains import optimal_block_length

selection = optimal_block_length(basin_rain_daily)
draws = chain_generator(master_seed, "met")
chain = sampler.stationary(start_ticks, 365, max(1.0, selection.stationary), draws)
```

By default the autocorrelations of the bandwidth search are `ρ(k) = R(k)/R(0)` as the paper defines
them. The published reference implementations (R `np::b.star`, Python `arch`) estimate them from lag
subsamples instead, so where an autocorrelation lies within rounding of the bound at the edge of the run
the choice of bandwidth can differ: 39 of a random panel of 1,500 autoregressive, moving-average and
integrated series of lengths 12 to 1,500 pick a different bandwidth than `arch`, and `np` and `arch`
disagree with each other on some short series. `optimal_block_length(series, convention="lag-subsample")`
follows `arch` 8.0.0's search instead (its lag-subsample correlations and `K_N = max(5, ⌊log10 n⌋)`);
it is offered for comparison with that implementation and is checked against `arch` on the committed
benchmark series only (`tests/chains/test_benchmarks.py`); no equivalence with either reference is
claimed beyond them. The selection records its `convention`.

## Sub-step structure

`refine_indices(daily_indices, 24)` expands a daily chain into the hours it covers, so a daily chain
resamples whole days and gathers their hourly values (the AORC default record).

## Refusals

Every refusal raises `ValueError` (`TypeError` for a record or window of the wrong type) naming the argument or
the season:

| Entry point | Refused |
|---|---|
| `ChainRecord` | a calendar that is not one-dimensional integer ticks, has fewer than two steps, leaves the .NET date range or does not advance by exactly `step_hours`; a record with no valid step; a validity mask of the wrong shape; features that are not `(N,)` or `(N, d)` or are non-finite at a valid step; feature weights without features or not one positive weight per feature |
| `SeasonWindow` | an unknown kind; a width that is not an integer or lies outside 0 to 182 days, 0 to 5 months, or 0 for `none` |
| `DateIndexChainSampler` | a sub-daily record step that does not divide a day; an unknown `season_anchor` |
| `pool` | a key, `min_run` or `phase` out of range |
| every method | a non-positive length; a start that is not an integer tick or whose horizon leaves the .NET range; on a sub-daily record, a start off the record's step-of-day grid; a uniform array that is not one-dimensional, too short, or outside [0, 1); a season pool with no admissible start or state ("widen the window, shorten the block or lengthen the record") |
| `block`, `variant_map` | a block length that is not a positive integer or exceeds the record |
| `stationary` | a mean block length below 1 or not finite; `circular=True` with a seasonal window |
| `knn` | a record without features; an unknown kernel or tie rule; `ties="share"` with the uniform kernel; `k` not a positive integer or larger than a visited pool |

| `batch` | a method outside `METHODS`; both or neither of `draws` and `seeds`; settings the method does not take; a `draws` array without one row per start |
| `gather` | indices or a variant map that are not one-dimensional integers; an index outside a series or the map |
| `optimal_block_length` | an unknown convention; a series that is not one-dimensional and finite, has fewer than 10 values or is constant |

## Worked example

The [chain records guide](../guides/chain-records.md#an-offline-example) builds a three-year synthetic record,
draws a kNN chain and a stationary chain with an automatic block length, and resamples a CSV record with
blocks; its code runs in the test suite (`tests/docs/test_guide_examples.py`).

## Verification

The `weathergenr` comparison establishes rank-selection equivalence only. Its generator bypasses the
weather generator's Markov occurrence filtering, monthly anomalies, three-day season window and same-year
rule, supplying this package's candidate pool and standardization instead. It does not establish
weather-generator equivalence. Pooled within-replicate run lengths are dependent because they sum to the
replicate horizon; their Kolmogorov-Smirnov comparisons are diagnostics, not calibrated independent-sample
significance tests. Exact reference settings and limitations are retained in
`tests/chains/assets/MANIFEST.md`.

The sample covariance comes from `pynumerics.statistics.autocorrelation(x, max_lag, "covariance")`, divisor `n`
at every lag, through RMC.Numerics. It accepts a finite one-dimensional series with at least two values and
an integer lag from one through `n - 1`; booleans and fractional lags are refused. For `[1, 3, 2, 5, 4]`,
the centered lag-product sums are `[10, 0, 1, -4, -2]`, giving `[2, 0, 0.2, -0.8, -0.4]` after division
by five. This finite-sample calculation does not establish flood-frequency applicability.

Beyond the closed-form and statistical checks of `tests/chains/test_statistics.py`, the sampler is benchmarked against independent
implementations (`tests/chains/test_benchmarks.py`; generators under `verification/r/chains/` and
`verification/python/chains/`, provenance and licences in `tests/chains/assets/MANIFEST.md`):

| Reference | What is compared | Agreement |
|---|---|---|
| Deltares `weathergenr` rank draw (`.knn_draw_one_rank`, MIT) | kNN chains over a gapped daily record with no window, day-of-year and month windows, both anchors, one to three weighted features, the default and a fixed `k`, driven by exported R uniforms | draw for draw, 2,195 draws (`ties="index"`) |
| `NPRED::knn` (GPL-3, run only), `x = y[t+1]`, `z = y[t]`, `reg = FALSE`, `tailcorrection = FALSE` | lag-1 single-site chains, the default ⌊0.5 + √n⌋ and a fixed `k` | draw for draw, 1,200 draws |
| `NPRED::knn` at a tied state (every dry day at distance zero) | its record-order tie rule against `ties="index"`; `ties="share"` against the exact tied-group law | exact; five binomial SE |
| R `boot::tsboot`, `tseries::tsbootstrap`, Python `arch.bootstrap` | stationary (circular) and moving-block bootstraps: replicate means, lag-1 autocorrelations, run lengths | KS p > 0.01 at fixed seeds; means within five SE |
| R `np::b.star`, Python `arch.bootstrap.optimal_block_length` | Politis-White stationary and circular block lengths on seven committed series | 1e-10 relative |

The kNN references choose the first rank with `u ≤ c_r` and the sampler the first with `u < c_r`; they
differ only for a uniform equal to a cut point. Both break equal distances by record order, which on a
precipitation-only feature sends the kernel's head to the earliest dry days; the default shared ties
remove that preference. The block-length references estimate the autocorrelations of the bandwidth
search from lag subsamples, the sampler from `R(k)/R(0)` as the paper defines them; a series with an
autocorrelation within rounding of the significance bound at the edge of the run can therefore select
a different bandwidth.

| Method | Tests |
|---|---|
| `block` | `tests/chains/test_sampler.py::test_block_starts_lie_in_the_pool_of_their_position_and_never_cross_gaps`, `tests/chains/test_season.py::test_block_pools_exclude_starts_whose_block_crosses_a_gap_or_the_end` |
| `stationary` | `tests/chains/test_sampler.py::test_stationary_restarts_are_exactly_the_restart_uniforms_without_forced_restarts`, `test_stationary_forces_a_restart_at_gaps_and_at_the_record_end_and_never_wraps_when_seasonal`, `tests/chains/test_statistics.py::test_stationary_block_lengths_are_geometric_with_mean_one_over_p`, `test_circular_stationary_bootstrap_preserves_the_sample_mean_in_expectation` |
| `knn` | `tests/chains/test_sampler.py::test_knn_chain_equals_the_direct_reading_of_the_algorithm`, `test_knn_defaults_share_ties_and_round_the_square_root_of_the_pool`, `test_knn_coefficients_are_the_weights_over_the_pool_sample_variances`, `tests/chains/test_statistics.py::test_lall_sharma_table_gives_the_exact_kernel_probabilities`, `test_knn_neighbours_lie_in_the_pool_of_the_previous_target_date`, `tests/chains/test_benchmarks.py::test_knn_matches_the_weathergenr_rank_draw_draw_for_draw`, `test_knn_matches_npred_lag_one_conditional_bootstrap_draw_for_draw` |
| `variant_map` | `tests/chains/test_sampler.py::test_variant_map_draws_month_pool_blocks_and_composes_with_inner_chains` |
| `batch` | `tests/chains/test_sampler.py::test_batches_equal_the_serial_calls`, `test_batch_validation` |
| draws and streams | `tests/chains/test_sampler.py::test_draw_counts_are_fixed_per_step`, `test_chains_are_prefix_consistent_in_the_horizon`, `test_chain_generator_uses_the_named_stream_funnel`, `test_mersenne_resolution_equals_the_twin_call_by_call` |
| `optimal_block_length` | `tests/chains/test_block_length.py` (every test), `tests/chains/test_benchmarks.py::test_politis_white_block_lengths_match_the_reference_implementations`, `test_lag_subsample_convention_matches_the_committed_arch_values` |
| record, fingerprint, gather | `tests/chains/test_record.py::test_fingerprint_is_the_documented_byte_layout`, `tests/chains/test_sampler.py::test_gather_copies_every_series_bit_for_bit_by_one_chain`, `test_refine_indices_expands_days_into_their_hours`, `tests/chains/test_statistics.py::test_one_shared_chain_keeps_the_cross_correlation_and_independent_chains_do_not` |

## References

- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
  Statistics*, 17(3), 1217-1241.
- Politis, D. N., and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical
  Association*, 89(428), 1303-1313.
- Lall, U., and Sharma, A. (1996). A nearest neighbor bootstrap for resampling hydrologic time series. *Water
  Resources Research*, 32(3), 679-693.
- Politis, D. N., and Romano, J. P. (1995). Bias-corrected nonparametric spectral estimation. *Journal of Time
  Series Analysis*, 16(1), 67-103. doi:10.1111/j.1467-9892.1995.tb00223.x (the flat-top lag window).
- Rajagopalan, B., and Lall, U. (1999). A k-nearest-neighbor simulator for daily precipitation and other weather
  variables. *Water Resources Research*, 35(10), 3089-3101. doi:10.1029/1999WR900028.
- Politis, D. N., and White, H. (2004). Automatic block-length selection for the dependent bootstrap.
  *Econometric Reviews*, 23(1), 53-70; Patton, A., Politis, D. N., and White, H. (2009). Correction.
  *Econometric Reviews*, 28(4), 372-375.

## API

::: stochastics.chains.block_length

::: stochastics.chains.record

::: stochastics.chains.season

::: stochastics.chains.sampler
