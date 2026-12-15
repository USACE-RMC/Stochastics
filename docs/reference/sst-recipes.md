# Storm-transposition recipes

The formulation, its assumptions and the verification record are on the technical reference page [Storm-transposition designs](../technical-reference/sst-designs.md).

`stochastics.recipe.sst` turns storm-transposition draws into event recipes (contract `stochastics.recipe` 1.0,
[Section 30](../contracts.md#30-event-recipe-stochasticsrecipe-10)). Every decision is made by the code that
already makes it: the sampling designs of `stochastics.transposition.designs` and the event samplers of
`stochastics.sampling`. The module adds the event loop, the streams, the weights and the recipe tables around
them.

## Fixed-quota designs

`generate_sst_fixed_quota` runs `UniformTranspositionDesign`, `EnumeratedDepthDesign` or
`ParametricTranspositionDesign` (with or without parent strata) through one event loop. For the same
configuration and master seed, the recipe holds the same draws bit for bit on every platform.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.transposition.designs import UniformTranspositionDesign

grid = GridDeclaration(time_step_hours=1.0, window_steps=96, critical_duration_hours=24.0)
recipe = generate_sst_fixed_quota(UniformTranspositionDesign(3), catalog, kernels, grid=grid,
                                  events_per_stratum=500, master_seed=12345)
```

| Recipe column | Decision |
|---|---|
| `stratum_id` | the design stratum s; events run stratum-major, E_s per stratum |
| `storm_index` | `design.sample_storm(s, u)`, u from the `Storms` stream |
| `placement_index` | `design.sample_placement(s, storm, v)`, v from `Placements` |
| `multiplier` | 1, or `design.sample_placed_multiplier(s, storm, placement, w)` with w from `Multipliers` when the design samples multipliers (the parametric design) |
| `raw_weight` | `design.compute_raw_weight(storm, placement, multiplier)` |
| `weight` | `pi_s / E_s` under unit raw weights; `pi_s * w_e / sum_k w_k` otherwise (the stratum sum accumulated left to right); the combined weight under parent strata |
| `basin_average_depth` | `design.evaluate_basin_depth` (the whole-block depth, or the global critical-duration peak of the parametric design) |
| `status` | 2 (a sampled non-exceeding draw that keeps its weight) below `minimum_basin_depth`, 0 otherwise |
| `month`, `event_start` | the storm date's month and the grid's anchor date for it |
| `draw_id` | the event-manifest `event_id` of the storm, placement and multiplier |
| `target`, `pair_index` | parametric design: the band's parent quantile and the depth-table pair, so `multiplier = target / depth` |
| `nonexceedance` | parent strata: the parent probability |

Under parent strata each bin is one `SstParentSampler.sample_fixed_quota_bin` batch: the `Multipliers` values are
its magnitude uniforms, the `Storms` values its pattern uniforms, and the `Placements` values are drawn but not
read, so every design keeps the three-stream draw count. The strata table holds the design's masses `pi_s`
(the magnitude bins' weights under parent strata), and the weights of a parent-strata recipe are
`unnormalized`; every other design is `self-normalized-within-stratum`. The annualization records
`lambda_basin = basin_hit_probability * catalog.operative_arrival_rate`.

| Mode | Stream layout | Draws |
|---|---|---|
| `PointEstimate` | `stochastics-single-pass-v1` | each stream one table of K * E_s values from `MersenneTwister(derive_seed(master, name))` |
| `FullUncertainty` | `stochastics-full-uncertainty-v1` | realization r's generator seeded with entry r of `seed_vector(master, name, R)`, drawn in event order; without a knowledge-uncertainty source, and with `catalog_uncertainty` or `rate_uncertainty`, through each realization's catalog variant or rate |
| `Predictive` | `stochastics-single-pass-v1` | with a catalog or rate source and `knowledge_groups` G only: G knowledge draws, each owning an equal quota of every stratum (`ku_group`) |

The knowledge-uncertainty draws, the `ku_group` layout and the identity that verifies the `Predictive` extension
are described on the [knowledge uncertainty](knowledge.md) page. `refuse_predictive_knowledge=True` refuses
`Predictive` with a catalog or rate source. `Predictive` without such a source, and slots in a
`Predictive` recipe, are refused (code `sst-mode` or `sst-slots`).

Event-cadence uniform and seed slots, such as a model's starting-pool uniforms and reservoir-uncertainty
seeds, are drawn from their own streams. The slots of a group share one stream, as the comonotonic starting
pools do. In `PointEstimate` a uniform slot is one table from `derive_seed(master, stream)`, and a seed slot is
`seed_vector(master, stream, n)`. In `FullUncertainty` realization r's generator is seeded with entry r of
`seed_vector(master, stream, R)`. It then draws one uniform, or one `Next(1, int.MaxValue)` seed, per event in
event order. Skipped and zero-mass events draw too, so the streams stay aligned.

### Model-held knowledge sources

In `FullUncertainty` the model's own knowledge sources reach the recipe as realization-cadence slots of its slot
table (a holder's adapter declares them after the event slots):

| Source | Slot | Kind | Recipe column |
|---|---|---|---|
| uncertain starting-pool curve | `StartingPool:{token}.Percentile` | percentile | `pct__StartingPool:{token}.Percentile` |
| starting-pool curve ensemble | `StartingPool:{token}.Row` | row (row count declared) | `row__StartingPool:{token}.Row` |
| fragility envelope | `ReservoirSrf:{token}` | percentile | `pct__ReservoirSrf:{token}` |
| junction rating envelope | `JunctionRating:{token}` | percentile | `pct__JunctionRating:{token}` |
| junction loss envelope | `JunctionLoss:{token}` | percentile | `pct__JunctionLoss:{token}` |
| parameter ensemble | `Parameters` | row (row count and weights declared) | `row__Parameters` |

The generator draws them in the same `draw_knowledge` call as the catalog or rate source, one value per
realization. The percentile slots share one epistemic design over their consumers (the slot name without
`.Percentile`) in ordinal order: a Latin hypercube at the `Epistemic` stream under
`epistemic_scheme="LatinHypercube"` (the default), or one stream `Epistemic:{consumer}` per consumer under
`"MonteCarlo"`, clamped to [1e-12, 1 - 1e-12]. Pass the holder's scheme, which
`export_sst_recipe_inputs(...)["epistemic_scheme"]` records. Each row slot picks one row per realization from its
row-pick stream: `Parameters.Uncertainty` walks the declared weights, and `StartingPool:{token}.Uncertainty` picks
a curve-ensemble variant uniformly. These are the streams and draw rules the rainfall- and volume-frequency
generators use for the same slots. `curve_row` stays -1, `areal_factor` 1 and `seasonality` zeros, and `configuration` records
`epistemic_scheme`. A seasonality source stays refused: storm dates fix the months. In `PointEstimate` these slots
are refused with code `sst-slots`, as is a `Predictive` recipe with any slot.

The event-manifest view (`stochastics.recipe.views.to_event_manifest`) of a generated recipe equals the manifest
that `stochastics.results.manifest_from_event_log` builds from a model's exported event log for the same
run, byte for byte once written.

## IID events, annual maxima and parent strata

The IID generators pass the sampler's uniforms through the existing product writers, so every product check
runs. `stochastics.recipe.views.to_sst_product` of the recipe returns the product the writer writes, arrays and
manifest; the product provenance records the uniforms' shape and SHA-256.

The uniforms come from exactly one source:

- **Derived streams (the default).** With `master_seed` and a count (`events`, or `years` for annual maxima),
  column j is `MersenneTwister(derive_seed(master_seed, name_j)).next_doubles(count)`, one stream per column, in
  the `stochastics-single-pass-v1` layout. The manifest's `streams` lists them, and the product provenance records the
  layout and the stream names beside the master seed.
- **Caller-supplied uniforms (the override).** An array of the sampler's shape, with `master_seed` as
  provenance. The recipe is the one earlier releases wrote for those uniforms, bit for bit: its manifest lists no
  stream and its provenance holds only the master seed and the uniforms' shape and SHA-256.

| Generator | Sampler call | Recipe design | Weight scope | Streams, in column order |
|---|---|---|---|---|
| `generate_sst_iid` | `sample_events` | `sst-iid` | `iid-event` | `IndependentEvents:SeverityBands`, `IndependentEvents:Storms`, `IndependentEvents:Placements`, `IndependentEvents:Magnitudes` |
| `generate_sst_annual_maxima` | `sample_annual_maxima` | `sst-annual-maxima` | `annual-maximum` | `AnnualMaxima:Probabilities`, `AnnualMaxima:Storms`, `AnnualMaxima:Placements` |
| `generate_sst_parent_events` | `sample_parent_events` | `sst-parametric` | the declared scope, unchanged | `ParentEvents:Strata`, `ParentEvents:Magnitudes`, `ParentEvents:Patterns` |

The annual CDF column must lie strictly inside (0, 1), so its derived values are the stream's `next_double` values
with exact zeros discarded, in stream order. Fixed quotas of the parent sampler ignore column zero: its stream is
not drawn and the column holds zeros. All ten names are normative registry rows (`stochastics.streams`).

### Poisson synthetic years

The rows of an IID recipe are independent storm occurrences; the post-processor's `PoissonEvents` measure reads
them as synthetic years, each holding a Poisson number of events at the sampler's operative arrival rate. With
`years` in place of `events`, `generate_sst_iid` and `generate_sst_parent_events` (`iid-event` scope) make that
decision too. The count of synthetic year $`y`$ is

```math
N_y = F^{-1}_{\mathrm{Poisson}(\lambda)}(u_y), \qquad u_y = \text{draw } y \text{ of }
\mathrm{MersenneTwister}(\mathrm{derive\_seed}(\text{master\_seed}, s)), \qquad (1)
```

with $`s`$ = `IndependentEvents:YearCounts` (IID sampler) or `ParentEvents:YearCounts` (parent sampler) and
$`F^{-1}`$ the RMC.Numerics Poisson inverse CDF (`pynumerics.distributions.Poisson.inverse_cdf`). The events are
drawn exactly as `events = sum(N_y)` draws them, so every event column equals that recipe's bit for bit; the recipe
adds `year_id` (the events fill the years in row order), `counts.synthetic_years`, the year-count stream in
`streams`, and `configuration.poisson_years` (stream, years, arrival rate, event total and the SHA-256 of the
little-endian int64 counts). `poisson_year_counts(sampler, years, master_seed=...)` returns the counts. A run whose
years hold no event is refused (draw more years). A recipe without `years` is unchanged.

## Cloud compute

A cloud-compute run is the whole recipe: one planner job generates it at one master seed, exactly as above, and
`stochastics.recipe.slices.write_slices` cuts its rows into per-block slices; each event job reads its rows with
`read_job` and never draws (contracts Section 30.10, and the guide *Recipes in cloud compute*). Every design and
event sampler of this page plans this way, in every mode it supports (the fixed-quota designs with catalog and rate
knowledge uncertainty, `Predictive` included), and the planned run equals the whole run bit for bit: decisions,
weights and the assembled curves (`tests/recipe/test_slices.py`). `fixed_quota_events_per_realization` gives the
job count of a fixed-quota run before the plan runs; an IID run over Poisson years has `sum(N_y)` jobs, which the
plan's slice index records. The retired per-event layout (`cc-per-event`) is refused by every reader.

## Weight scopes and refusals

Fixed-quota rows are stratum contributions and annual rows are one draw per synthetic year; neither is an IID
Poisson event likelihood. `iid_poisson_log_weights` is the one way to hand recipe rows to consumer-owned Poisson
year counts (`stochastics.sampling.annual.accumulate_years`), and it accepts only `iid-event` recipes. Every
refusal raises `RecipeValidationError` with a stable code:

| Code | Refused |
|---|---|
| `fixed-quota-as-iid` | fixed-quota rows offered as IID Poisson events |
| `annual-as-iid` | annual rows offered as IID Poisson events |
| `sst-weight-scope` | a scope the draws were not made under |
| `sst-mode` | `Predictive` without a catalog or rate source (or with one under `refuse_predictive_knowledge`), or more than one `PointEstimate` or `Predictive` realization |
| `sst-knowledge` | both a catalog and a rate source, a source in `PointEstimate`, `Predictive` without `knowledge_groups`, `knowledge_groups` outside `Predictive`, or the catalog bootstrap with the parametric design |
| `ku-groups` | `events_per_stratum` not a multiple of `knowledge_groups` |
| `sst-slots` | a realization-cadence percentile or row slot outside `FullUncertainty` (or the `FrequencyCurve` slot), any other slot that is not event-cadence uniform or seed, or any slot in a `Predictive` recipe |
| `sst-binding` | a storm step or length the grid cannot route, or a parametric parent in other units or at another duration |
| `sst-sources` | an event sampler's uniforms from no source or two: caller uniforms with an event or year count, a derived draw without its master seed or count, both events and years, or years outside the `iid-event` scope |

## Comparison with a captured recipe

A recipe can be captured from a model that runs the same design in two ways:

- From its exported event log, with `recipe_from_sst_event_log`. For the parametric design the log carries
  `TargetBasinAverageDepths`, the parent magnitude each multiplier was divided from. The exported key
  `target_basin_average_depths` becomes the `target` column. The log covers only the first
  `EventLogRealizationLimit` realizations, and it holds no slot values or knowledge rows.
- From the model's native capture, through the holder's adapter.
  It holds every realization, the parametric `target`, `pair_index` and parent-strata `nonexceedance`, the slot
  values, the knowledge rows and catalog chains, and the design's stratum masses.

`capture_differences(generated, captured)` compares a generated recipe with a captured one, and returns the
names that differ. It compares:

- the manifest's design, mode, scope, counts, layout, master seed, catalog and grid fingerprints and
  `lambda_basin`;
- every `CAPTURE_COLUMNS` event column, floats by their bits;
- the parametric `target` whenever either recipe carries it, and `CAPTURE_DETAIL_COLUMNS` when both do;
- every `u__` and `seed__` slot column either recipe carries;
- the realization table's `CAPTURE_REALIZATION_COLUMNS`, every `pct__` and `row__` knowledge slot column either
  recipe carries, and the chains;
- the strata table's realizations, strata and event counts.

Stratum masses are not compared, because a recipe captured from an event log has the logged weights' sums as
its masses. Compare a native capture's masses directly.

## Study options

`stochastics.recipe.options.SstOptions` is the one schema of a storm-transposition study's options, the `recipe` block of a
study file: the domain (`user`, `slam` or `grow`), the critical duration, the normal grid, the arrivals, the parent
distribution, storm sampling, temperature, initial conditions, sampling, the catalog's selection and the uncertainty. Each
section is a frozen dataclass with its defaults and `from_dict`/`to_dict`; a value out of range, a setting given twice and
two settings that cannot run together are refused, each naming its key. The flat keys of earlier study files still read,
and `flat_choices` and `changes_beyond_flat` give a default recipe's record its earlier form. `describe` returns one
`OptionRow` per setting in force: its label, its value in words, whether it is the default, and the path that reads it,
`rainfall`, `routed` or `both`. A holder reads the schema and holds no copy.

```python
from stochastics.recipe.options import SstOptions

options = SstOptions.from_dict({"normal_grid": "aorc-mean", "arrivals": {"rate": "counted"}})
for row in options.describe():
    print(row.section, row.label, row.value, "(default)" if row.default else "", row.path)
```

The Hamon coefficient's default is the study's, 0.0065 (`STUDY_HAMON_COEFFICIENT`); the apply kernel's, 0.0055
(`stochastics.apply.temperature.DEFAULT_HAMON_COEFFICIENT`), differs on purpose, and a report shows the value used.

::: stochastics.recipe.options

::: stochastics.recipe.sst
