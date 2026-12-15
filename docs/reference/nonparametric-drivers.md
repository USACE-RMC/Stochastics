# Nonparametric drivers

`stochastics.recipe.chain_drivers` writes the recipes of the two nonparametric drivers: the inflow-record
driver (design `chain-inflow-events`, column `chain__primary`) and the continuous meteorologic driver (design
`chain-continuous`, column `chain__met`). Both are built on the date-index chain sampler
([`stochastics.chains`](chains.md)); the [guide](../guides/nonparametric-drivers.md) shows the whole loop
from record to frequency curve.

## Structures

Let the record have steps `i = 0 … N − 1` on step Δt with validity `v_i`, and let `Y` be the synthetic years per
realization.

**Event windows** (inflow driver). For each synthetic year `y = 0 … Y − 1` and each listed month `m_w`
(`w = 0 … W − 1`) there is one row and one chain of `L = window_steps` record steps. The row's `event_start` is
τ₀ = `(anchor_year, m_w, anchor_day_of_month)` of the grid (naive .NET ticks) and its `month` is `m_w`. The chain
uses the **event** season anchor: every start is drawn from the pool of τ₀ (default `SeasonWindow.month(1)`, the
months `m_w − 1 … m_w + 1` wrapping the year). Row `e = yW + w`, `year_id = y`.

**Horizons** (both drivers). With `H = horizon_years` and start month `m₀`, horizon `h = 0 … Y/H − 1` is one
chain over the real proleptic calendar from τ₀ = `(anchor_year, m₀, 1)` to `(anchor_year + H, m₀, 1)`, so
`L = (τ_H − τ₀)/Δt` steps (Δt must divide a day; leap days are kept). The chain uses the **position** anchor:
the pool is re-evaluated at τ_k = τ₀ + kΔt (default `SeasonWindow.day_of_year(15)`). The horizon contributes
`H` rows, row `e = hH + j` with `event_start = (anchor_year + j, m₀, 1)`, `month = m₀`, `year_id = e`, every
row referencing the horizon's chain. `step_year_ids` assigns step `k` to the last row of the chain whose
`event_start ≤ τ₀ + kΔt`.

Every row has `stratum_id = −1`, `status = 0`, `weight = 1/Y`, `log_weight = 0`, `block_id = −1` and no
`draw_id`; the manifest declares `weight_scope = "nominal-year"`, `normalization = "unnormalized"` and
`counts.synthetic_years = Y`.

## Chain methods

The chain of a row is one of the sampler's methods with its documented draw counts:

| `method` | Settings | Rule (section 10 of the design, the [chains reference](chains.md)) |
|---|---|---|
| `"block"` | `block_steps` = L_b | a start from the pool at every k ≡ 0 (mod L_b), then consecutive steps |
| `"stationary"` | `mean_block_steps` = 1/p, `circular` | restart with probability p (forced at a gap or the record end), start from the pool of τ_k |
| `"knn"` | `k` (default ⌊0.5 + √n⌋, n the pool size) | Lall-Sharma 1/j kernel over the standardized feature distance, shared ties, successor of the chosen neighbour |

Pools exclude invalid steps, so no chain step is a gap; a block start needs L_b valid steps of room and a kNN
state a valid successor.

## Record knowledge uncertainty

With `record_uncertainty=True` a record variant is drawn by the year-block bootstrap: `variant_map` with
`L_b = variant_block_steps` (default 365 days of steps) over the record's own axis, each block start from the
pool of its position's day of year (default ±15 days). The variant is an index map `v` stored in the chain
table. The chains of the variant's realization (`FullUncertainty`, referenced by the realization table's
`variant__<record_id>`) or knowledge group (`Predictive`: the horizon, or the synthetic year of event windows;
event columns `variant__<record_id>` and `ku_group`) are drawn on the variant record, so their indices are
positions and the record index of step `k` is `v[i_k]` (`source_indices`).

## Streams and seeds

| Stream | Consumer | Seed of chain `c` or variant `g` |
|---|---|---|
| `Chain:primary`, `Chain:met` | `chain__<role>` | single pass: `seed_vector(master, "Chain:<role>", C)[c]`; `FullUncertainty`: realization `r` seeds a Mersenne Twister with `seed_vector(master, "Chain:<role>", R)[r]` and draws its `C` chain seeds with `next_integers(1, 2³¹ − 1, C)` |
| `Chain:primary.Variant`, `Chain:met.Variant` | `variant__<record_id>` | `seed_vector(master, "Chain:<role>.Variant", G)[g]` for realization or group `g` |

Each chain then runs its own Mersenne Twister. The manifest records the streams with layout
`stochastics-single-pass-v1` (single pass) or `stochastics-full-uncertainty-v1`. Prefix consistency: a longer horizon extends a shorter one step for step, more horizons,
years or realizations extend fewer.

## Manifest

`configuration` records the driver, role, method and settings, season window and anchor, `record_step_hours`,
`record_id`, the kNN feature names, the structure (`chain_steps`, `years`, `anchor_year`, and `months` with
`anchor_day_of_month`, or `horizon_years`, `horizons` and `horizon_start_month`) and the record-uncertainty
settings. `inputs.record_fingerprints` maps the record identity to its `ChainRecord.fingerprint` (calendar,
validity and features). `numerics_version` is set when kNN uses RMC.Numerics for the pool standard deviations.

## Gathering the forcing

`stochastics.apply.chains` applies a recipe's decisions to the record that holds the values. The unit of work is a
chain group (`chain_groups`): the rows of one chain in one realization, ordered by `event_start`, so a horizon's
synthetic years run as one continuous window and an event window runs alone. A cloud-compute run gives each group
one event job (contracts Section 30.10); `stochastics.recipe.chain_drivers.chain_events_per_realization` returns the
groups of one realization from the structure alone, before any record is read. For the group's chain
$`c = (i_0, \dots, i_{L-1})`$, its record variant $`v`$ (the identity map without record knowledge uncertainty) and any
series $`x`$ of the record, `gather_chain` returns

```math
y[k] = x\big[v[i_k]\big], \qquad k = 0, \dots, L-1, \qquad (1)
```

a copy, so every gathered value is bitwise a record value. One index vector serves every series and every column,
which is the multi-site and cross-variable coherence of the drivers: precipitation at every sub-basin, temperature
and inflows on step $`k`$ all come from record date $`t_{v[i_k]}`$.

| Output | Meaning |
|---|---|
| `start_ticks` | the first row's `event_start`, the interval start of step 0 |
| `step_hours` | the record step, or the fine record's |
| `source_indices` | $`v[i_k]`$ on the record step |
| `indices` | the indices the values were read at: `source_indices`, or with `fine_record` the refinement $`f \cdot v[i_k] + o + j`$, $`j = 0, \dots, f-1`$, for $`f`$ fine steps per record step and the fine record's offset $`o`$ (`subdaily_indices`) |
| `year_ids` | the synthetic year of every gathered step (`step_year_ids`, each repeated $`f`$ times with a fine record) |
| `values`, `units`, `columns` | the read-only gathered series with their unit labels and column labels |

Checks before the gather: the record's chain fingerprint, rebuilt with the recorded kNN features (or `features=`)
and the governing `series=`, must equal `inputs.record_fingerprints`, so a different record is refused rather than
silently gathered; the record step must equal `record_step_hours`; the gathered step must equal the recipe grid's
`time_step_hours`. A fine record is the holder's own: its values are not fingerprinted by the recipe, and only its
calendar's phase and coverage are checked.

A model then runs each window from `start_ticks` on the gathered step, carrying its state through the group's
rows, and returns for each row its harvested outcome over the steps whose `year_ids` equal the row's `year_id`.
Any model reads the same windows.

## Assumptions

- The record is on a regular calendar on its chain step (the record readers regrid; see
  [Records for date-index chains](../guides/chain-records.md)), and the model grid step divides it.
- A horizon starts at the grid's anchor year on the first of its start month; the model initializes its own
  state there.
- The `nominal-year` measure takes one maximum per synthetic year; event windows of a year are independent
  draws.

## Verification

`tests/recipe/test_chain_drivers.py`:

| Test | Kind | Establishes |
|---|---|---|
| `test_recipes_validate_and_round_trip_through_parquet` | contract | both designs, every mode, Parquet round trip with the fingerprint |
| `test_event_window_rows_carry_their_year_month_anchor_and_weight`, `test_horizon_rows_and_step_year_ids_follow_the_calendar_years` | exact | `year_id`, `event_start`, `month`, weights; days per synthetic year 365 or 366 |
| `test_the_manifest_records_its_streams_record_and_configuration` | exact | streams, record fingerprint, configuration |
| `test_recipes_are_deterministic_for_a_seed`, `test_single_pass_chain_seeds_are_the_seed_vector_of_the_stream`, `test_horizons_are_prefix_consistent_and_more_years_extend_fewer`, `test_full_uncertainty_realizations_extend_with_more_realizations` | determinism | the seeding rule and prefix consistency |
| `test_event_window_steps_follow_the_month_rule_of_their_anchor`, `test_horizon_steps_follow_the_day_of_year_rule_at_every_position`, `test_chains_never_visit_a_gap` | property | every step obeys its season pool rule and is valid |
| `test_one_chain_gathers_every_series_from_the_same_record_dates`, `test_one_shared_chain_keeps_the_cross_correlation_independent_chains_lose` | property, statistical (5 SE) | multi-site and cross-variable coherence |
| `test_full_uncertainty_variants_are_year_blocks_referenced_per_realization`, `test_predictive_variants_follow_the_knowledge_groups`, `test_gather_by_source_indices_matches_the_chain_gather_with_the_variant` | exact | variant maps and their composition |
| `test_invalid_configurations_are_refused_with_a_named_reason` | refusals | every refusal names its reason |
| `test_annual_maximum_assembly_reads_the_year_maxima_of_the_routed_rows` | regression | recipe ⨝ responses through `AnnualMaximum` equals the plotting-position read of the year maxima |
| `test_driver_windows_agree_in_law_with_the_reference_bootstraps` | independent implementations (distributional) | event windows with no season conditioning against R `boot::tsboot`, `tseries::tsbootstrap` and Python `arch` (the committed benchmarks of `tests/chains/assets`): KS p > 0.01 and means within 5 SE |
| `test_the_guide_worked_example_runs` | documentation | the guide's example runs |
| `tests/apply/test_chain_apply.py` | exact (bitwise) | eq. (1): every gathered series and column equals the record indexed by `source_indices` in all three modes; values encoding (site, step) decode to one record step per chain step across every site; the hourly refinement equals the hourly record indexed by `subdaily_indices`; group layout and year ids; the record, step and design refusals |

The chain methods themselves are verified in `tests/chains/` (closed forms, and the
weathergenr, NPRED, boot, tseries, arch and np benchmarks). No independent implementation of a whole
nonparametric flood-frequency driver is used as a benchmark; the driver-level checks are the structure,
property and distributional checks above.

## References

- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
  Statistics* 17(3), 1217–1241.
- Politis, D. N., and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical
  Association* 89(428), 1303–1313.
- Lall, U., and Sharma, A. (1996). A nearest neighbor bootstrap for resampling hydrologic time series. *Water
  Resources Research* 32(3), 679–693.
- Rajagopalan, B., and Lall, U. (1999). A k-nearest-neighbor simulator for daily precipitation and other weather
  variables. *Water Resources Research* 35(10), 3089–3101.
- Buishand, T. A., and Brandsma, T. (2001). Multisite simulation of daily precipitation and temperature in the
  Rhine basin by nearest-neighbor resampling. *Water Resources Research* 37(11), 2761–2776.

::: stochastics.recipe.chain_drivers

::: stochastics.apply.chains
