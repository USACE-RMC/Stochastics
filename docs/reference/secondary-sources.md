# Secondary sources

The formulation, its assumptions and the verification record are on the technical reference page [Secondary sources](../technical-reference/secondary-sources.md).

`stochastics.recipe.secondaries` adds the decisions of secondary inflow sources to a primary event recipe:
copula-linked magnitudes with a pattern pick and scale, and seasonal date-index chains with optional record
knowledge uncertainty. The user guide is [Secondary sources in a recipe](../guides/secondary-sources.md); the
chain sampler is [Date-index chains](chains.md); the recipe contract is [Event recipes](recipe.md).

<!-- snippet: skip fragment: the runnable example is in the secondary-sources guide -->
```python
from stochastics.recipe.secondaries import CopulaLinkedSecondary, SeasonalSecondary, add_secondaries

recipe = add_secondaries(primary, [CopulaLinkedSecondary(token, copula, marginal, patterns, 72.0),
                                   SeasonalSecondary(token_2, "knn", record, variant_block_steps=365)],
                         mode="default")
```

## Copula-linked secondaries

### Conditional sampling

Let `C` be a bivariate copula on the primary's non-exceedance probability `U₁` (X) and the secondary's `U₂`
(Y). Given the primary event's `p`, the conditional distribution of `U₂` is the partial derivative

```math
C_{2\mid 1}(u_2 \mid p) = \frac{\partial C(p, u_2)}{\partial p}
```

and a draw is its inverse at an independent uniform `v`:

```math
u_2 = \mathop{\mathrm{clamp}}\!\Big(C_{2\mid 1}^{-1}\big(\mathop{\mathrm{clamp}}(v) \,\big|\, p\big)\Big),
\qquad \mathop{\mathrm{clamp}}(x) = \min\big(\max(x, 10^{-12}),\ 1 - 10^{-12}\big).
```

RMC.Numerics evaluates it: `copula.inverse_cdf(p, v)[1]` (`BivariateCopula.InverseCDF`), in closed form for
the Normal, Clayton, Frank and Ali-Mikhail-Haq families, through the Student-t quantile for the Student-t
copula, and by a Brent solve of `C_{2|1}(u₂ | p) = v` for the Gumbel and Joe families. The secondary marginal
`G` (RMC.Numerics, `InverseCDF`) maps `u₂` to a magnitude `x₂ = G⁻¹(u₂)`; the target mean flow over the
secondary's own critical duration `D₂` (hours) is

```math
\bar q_2 = \begin{cases} x_2 & \text{basis }\texttt{average\_flow}\\[2pt]
\dfrac{x_2}{D_2 \cdot k_{\text{unit}}} & \text{basis }\texttt{volume}\end{cases},\qquad
k_{\text{unit}} = \begin{cases}3600/43560\ \text{acre-ft per cfs-hour} & \text{USCustomary}
\\ 3600\ \text{m}^3\text{ per (m}^3\text{/s)-hour} & \text{Metric}\end{cases}
```

(`STORAGE_PER_FLOW_HOUR`, the reference `UnitConstants.StoragePerFlowHour`; `D₂ · k` is evaluated first,
then the division). The pattern pick uses the event month's pool of the secondary's own patterns (eligible in
the month, positive weight), cumulative weights `c_k = Σ_{j≤k} w_j / W` accumulated in declared order with the
last set to exactly 1, and an independent uniform `w`: the pattern is the first `k` with `w < c_k`, else the
last. The scale factor is `λ = q̄₂ / peak_value` with `peak_value` the pattern's peak-window mean flow over
`D₂` (the summary's `peak_value`, equal to `HydrographPatternSet.GetPeakWindowMeanFlow`).

### Streams

| Layout | Conditional uniform `v` | Pattern uniform `w` |
|---|---|---|
| single pass (`stochastics-single-pass-v1`: PointEstimate, Predictive) | `NextDouble` table of `MersenneTwister(derive_seed(seed, "Secondary:<token>.Conditional"))`, one per event | the same of `"Secondary:<token>.Patterns"` |
| `stochastics-full-uncertainty-v1` | per realization `r`, `MersenneTwister(seed_vector(seed, "Secondary:<token>.Conditional", R)[r])`, serial over the realization's events | the same of `.Patterns` |

Every event draws, routed or not.

### Parameters

| Field | Units / domain |
|---|---|
| `token` | `{64 lower-case hex}#{occurrence}` |
| `copula` | `pynumerics.copulas` family; dependence parameter within `[ThetaMinimum, ThetaMaximum]`; Student-t needs ν > 2. A private clone is kept |
| `marginal` | any RMC.Numerics univariate distribution; mean flow (cfs or m³/s) or volume (acre-ft or m³) per `basis`. A private clone is kept |
| `patterns` | `PatternSummaryTable`, kind `hydrograph`, `value_unit` `cfs` (USCustomary grid) or `m3/s` (Metric) |
| `critical_duration_hours` | positive, a whole number of model steps, at most the window |
| `basis` | `"average_flow"` or `"volume"` |

The declaration takes the marginal separately, clones copula and marginal, and never reads the copula's attached
marginals, so the decisions do not depend on how `BivariateCopula.Clone` treats them.

## Seasonal secondaries

A seasonal secondary emits an event-window chain of length `L = grid.window_steps` over its record with
`SeasonWindow.month(m)` and `season_anchor="event"`: every candidate lies in the event month plus or minus `m`
months, for the whole window. A block chain draws a start per block of `L_b` steps;
a kNN chain draws a first state from the month pool, then at each step a neighbour of the current state among
the pool's states with a successor, and emits that neighbour's successor. Gathering the record by the chain
gives the event window, `y[k] = x[i_k]`. See [Date-index chains](chains.md) for the algorithms and draw counts.

- chains: one shared chain per routed event for every seasonal secondary (every `chain__secondary:<token>` column names the same `chain_id`)
- kNN: `knn(kernel="lall-sharma", ties="share")`, `k = ⌊0.5 + √n⌋` unless declared, distance standardized per feature
- month tolerance: declared, else 1
- stream: `Chain:secondary` (`chain_generator(seed, "secondary")`), one generator consumed serially by the routed events in event order

Unrouted events (status other than 0) carry `-1` and consume no draws.

### Record knowledge uncertainty

`variant_block_steps = L_v` resamples the record once per knowledge-uncertainty draw into a month-aligned
variant: at positions `0, L_v, 2L_v, ...` a block of `L_v` steps starting in that position's month pool (plus or
minus `m` months), so the variant keeps the record's date axis (`DateIndexChainSampler.variant_map`). The variant is an index map `v` stored as a chain; inner chains
index positions of the variant (`sampler.on_variant(v)`; kNN distances use the variant's values) and the
record step of chain step `k` is `v[i_k]`.

| Mode of the recipe | Where the variant lives | Stream |
|---|---|---|
| FullUncertainty | `realizations.variant__<record_id>` (one per realization) | `Chain:secondary.Variant`, serial over realizations |
| Predictive | event column `variant__<record_id>` with `ku_group` (added as the event index when absent) | `Chain:secondary.Variant`, serial over the `ku_group` values in ascending order; every event of a group names the group's variant |
| PointEstimate | refused | |

`record_id` is the record's own `record_id`, else the token. The record fingerprints are recorded under
`inputs.record_fingerprints`.

## Recipe changes

`add_secondaries` keeps the primary's chunk boundaries, appends chains after the primary's chain ids, appends
the streams to `manifest.streams` (layout: the recipe's), and records `configuration.secondaries` (`mode`, one
declaration per token with the resolved settings, the stream names). The result is checked by the recipe's own
validation; the column families `u2__`, `target__`, `pattern_id__`, `scale_factor__`, `chain__` and `variant__`
are those of the recipe contract.

### Secondary pattern summaries

Each copula-linked secondary's `PatternSummaryTable` is stored in the recipe member `Recipe.secondary_patterns`
(content token to table, sorted by token; the tables of secondaries added earlier are kept when `add_secondaries`
is applied again). The recipe validation checks:

| Rule | Code |
|---|---|
| every `pattern_id__<token>` column has the table of `<token>`, and so does every declaration recording `pattern_table_sha256` (on a declared recipe too) | `secondary-patterns-missing` |
| every value of `pattern_id__<token>` is below the row count of the token's table (the column family's own domain, -1 or more on unrouted rows and 0 or more on routed rows, still applies) | `pattern-reference` |
| `configuration.secondaries.declarations.<token>.pattern_table_sha256` equals the table's content SHA-256 (the canonical table stream with member name `patterns`) | `input-fingerprint` |
| in a materialized recipe, every stored table is indexed by a `pattern_id__` column | `secondary-patterns-unused` |
| keys are content tokens `[0-9a-f]{64}#[0-9]+` and values non-empty `PatternSummaryTable`s | `secondary-patterns` |

`write_recipe` writes each table to `secondary-patterns-<hex>-<occurrence>.parquet`
(`stochastics.recipe.parquet.secondary_pattern_file_name`: the token with `#` written as `-`, one name per content
token and valid on every file system), with the recipe file metadata of member `secondary_patterns:<token>`
(`SECONDARY_PATTERN_MEMBER_PREFIX`) and chunk `-1`, and records it in the manifest's `members` under that name.
`read_recipe` reads every `secondary_patterns:` member and checks its file name, byte and content digests and
metadata (`member-metadata`, `member-digest`, `member-missing`). The members are outside the recipe fingerprint,
like every file record; the table is bound to the decisions through the recorded `pattern_table_sha256`. A recipe
without the member writes no extra file and no extra member record, so its files and fingerprints are the ones it
had before the member existed.

## Assumptions and limits

- The primary recipe supplies `nonexceedance` (copula-linked) and `month`, `event_start` and `status`. Seasonal
  secondaries apply to volume-frequency, rainfall-frequency and storm-transposition recipes; in a
  storm-transposition recipe the chain month is the storm's month (`event_start` is the anchor of that month).
  Copula-linked secondaries require a `volume-frequency` recipe: they condition on the flow-based primary event.
- `pattern_id__<token>` indexes the secondary's own pattern summaries; a recipe written before that member
  existed and carrying the column is refused (`secondary-patterns-missing`).
- The copula parameters are fixed across realizations.
- The record is regridded to the model step by its holder; only its calendar, validity and features enter.

## Applying the decisions

`stochastics.apply.secondaries` applies one event's decision of each sampled secondary:

| Kernel | Writes |
|---|---|
| `write_copula_secondary_event(recipe, event_index, token, patterns, destination, scaling_mode=...)` | the secondary's own prepared hydrograph `pattern_id__<token>` scaled by `scale_factor__<token>` (`write_scaled_hydrograph`; `entire_pattern` by default, the default of a secondary pattern set, or `peak_duration_window` over the secondary's own critical duration) |
| `write_seasonal_secondary_event(recipe, event_index, token, series, destination, record=...)` | the window `series[variant[chain]]` (`series[chain]` without a variant): the secondary's regridded record read at the chain's positions |
| `secondary_record_indices(recipe, event_index, token)` | those composed positions |
| `secondary_sources(recipe)` | `{token: option}` of the recipe's decided secondaries |

The prepared patterns must be the ones the recipe decided the secondary on (the content SHA-256 of their summary
equals `recipe.secondary_patterns[token]`), on the recipe's step and window; a given chain record must carry the
recorded fingerprint. The variant is the event's `variant__<record_id>` column (Predictive) or its realization's
(FullUncertainty), `record_id` being the declaration's. Skipped events are refused, never
written as zero flow. Every seasonal secondary shares one chain, and each gathers its own
series of the shared record by it.

## Verification

| Evidence | Test | Kind |
|---|---|---|
| Copula-linked draws: the conditional inverse, the marginal quantile and the pattern pick, row by row, equal the per-event scalar calls bit for bit (Gumbel, Normal, Clayton, Frank) | `tests/recipe/test_secondaries.py::test_copula_linked_draws_are_bitwise_the_per_event_scalar_calls` | regression |
| Default mode: one shared chain, determinism, the Lall-Sharma chains from `Chain:secondary`, a variant per `ku_group` | `tests/recipe/test_secondaries.py::test_default_mode_shares_one_chain_and_is_deterministic`, `::test_default_mode_draws_lall_sharma_chains_from_the_secondary_stream`, `::test_predictive_default_mode_shares_a_variant_within_a_ku_group` | regression |
| Recipe validity and Parquet round trip; Mode 2 recipes; refusals; the guide's example | `tests/recipe/test_secondaries.py` | regression |
| A secondary pattern set larger than the primary's is stored and indexed (single pass and full uncertainty) | `tests/recipe/test_secondary_patterns.py::test_a_secondary_pattern_set_larger_than_the_primary_is_stored_and_indexed` | regression |
| The member's validation rules and refusal codes, the byte-for-byte Parquet round trip, the reader's refusals | `tests/recipe/test_secondary_patterns.py` | regression |
| The kernels against their definitions: scaled patterns in both scaling modes, gathers through the event's and the realization's variant refusals | `tests/apply/test_secondary_apply.py` | regression |
| Recipes without the member (Mode 2 and full-uncertainty fixture recipes, a rainfall point recipe, volume-frequency primaries with seasonal secondaries) keep the recipe fingerprint, every content SHA-256 and every file SHA-256 recorded before the member existed, per platform | `tests/recipe/test_secondary_patterns.py::test_recipes_without_secondary_patterns_keep_their_identities` | pinned identities (`tests/recipe/data/recipe-identities-without-secondary-patterns.json`) |

The kNN kernel, the shared-tie rule and the block and variant algorithms are verified in
the chain sampler's own tests ([Date-index chains](chains.md)).

## References

- Genest, C., and MacKay, J. (1986). The joy of copulas: bivariate distributions with uniform marginals.
  *The American Statistician* 40(4), 280-283.
- Joe, H. (2014). *Dependence Modeling with Copulas*. CRC Press.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
  Statistics* 17(3), 1217-1241.
- Lall, U., and Sharma, A. (1996). A nearest neighbor bootstrap for resampling hydrologic time series.
  *Water Resources Research* 32(3), 679-693.

::: stochastics.recipe.secondaries

::: stochastics.apply.secondaries
