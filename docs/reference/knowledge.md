# Knowledge uncertainty

`stochastics.knowledge` draws the knowledge-uncertainty (KU) values of a stochastic run and lays them out as
recipe columns. `stochastics.streams` is the machine-readable list of every stream name the package and the
models it serves pass to `derive_seed`.

Stochastics is the seed authority. It draws every KU value once per run and writes the value into the recipe; a
model reads the value and never re-derives the stream.

## Epistemic percentiles

Every percentile-driven source reads one column of a shared design. Examples are an uncertain-curve
starting pool, a fragility or junction curve, a tabular frequency curve and the areal-reduction curve.

```python
from stochastics.knowledge import assign_epistemic_percentiles

drawn = assign_epistemic_percentiles(["FrequencyCurve", "ArealReduction"], count=500, master_seed=12345)
drawn.names                 # ('ArealReduction', 'FrequencyCurve'): StringComparer.Ordinal order
drawn.column("FrequencyCurve")
```

The columns are sorted by UTF-16 code units, which is `StringComparer.Ordinal`. Python's `sorted` orders by
code point, so the two disagree for names outside the Basic Multilingual Plane.

- **`LatinHypercube`** (the default) draws one RMC.Numerics `LatinHypercube.Random(count, k,
  derive_seed(master, "Epistemic"))` design.
- **`MonteCarlo`** draws one Mersenne Twister table per consumer at `"Epistemic:" + name`.

Every value is clamped to [1e-12, 1 − 1e-12].

The sort key is the consumer name. A starting pool's percentile slot is named
`StartingPool:{token}.Percentile`, but its column sorts at `StartingPool:{token}`. Because `.` sorts below every
digit, ordinal order of the slot names gives the same order as the consumer names.

## Sources

| Function | Draws | Stream |
|---|---|---|
| `parameter_rows` | parameter-ensemble rows | `Parameters.Uncertainty` |
| `curve_rows` | frequency-curve ensemble rows | `FrequencyCurve.Uncertainty` |
| `pool_variant_rows` | starting-pool curve-ensemble rows | `StartingPool:{token}.Uncertainty` |
| `SeasonalitySource` (Wilson score, Dirichlet) | monthly flood-seasonality PMFs | `Seasonality.Uncertainty` |
| `sample_month` | a month from a seasonality PMF | (a supplied uniform) |

How the sources draw:

- **Ensemble rows.** When the realization count equals the rows and every weight is equal (all zero included),
  the map is the identity, every row once (`ParameterEnsembleBinding.MapEnsembleRows`). Otherwise rows are drawn
  by weight with replacement, through the frequency curve's own walk
  (`stochastics.frequency.ensemble.draw_weighted_rows`), so the weights decide the rows with and without a
  sampling plan.
- **Areal reduction.** The `ArealReductionSource` and the catalog and rate sources (`stochastics.catalog.bootstrap`)
  are the existing twins, used unchanged.
- **Dirichlet seasonality** draws `Dirichlet(alpha).GenerateRandomValues(count, seed)` with RMC.Numerics itself,
  through the `pynumerics` wrapper `pynumerics.multivariate.Dirichlet`; each row is a realization's PMF. The draws
  compose gamma inverse CDFs, which follow the platform C runtime: they are bit for bit the same on one platform
  and agree within a few ulps across platforms.

## Pool source names

Each name has one meaning:

- `StartingPool:{token}.Uncertainty` is the row-pick stream of a **curve-ensemble** pool source, never a slot;
- `StartingPool:{token}.Row` is the row slot of a **curve-ensemble** pool source (`pool_row_slot`). It is a
  slot, not a stream: its rows are drawn from the row-pick stream `StartingPool:{token}.Uncertainty`;
- `StartingPool:{token}.Percentile` is the percentile slot of an **uncertain-curve** pool source. It is a slot,
  not a stream: its values are the `Epistemic` design's column of the consumer `StartingPool:{token}`.

A pool source is one or the other:

- `check_pool_source_use` refuses a source configured both ways (code `pool-dual-use`);
- the recipe refuses any percentile or row slot whose name is also a derived stream (code
  `slot-stream-collision`), and the generators refuse an event-cadence slot named after a knowledge-uncertainty
  stream (`stochastics.streams.is_knowledge_stream`);
- `stochastics.streams.resolve` finds the stream in the knowledge table and both slots among the reserved names.

## Recipe layouts

`draw_knowledge(KnowledgeConfig(...), count, master_seed)` draws every KU value for `count` draws, each stream from
`derive_seed(master_seed, name)`. A cloud-compute run draws them once, in its planner, for the whole run.

| Mode | Layout |
|---|---|
| `FullUncertainty` | `realization_table(draws)`: one `realizations.parquet` row per realization; `chain_table(draws)`: the catalog multisets |
| `Predictive`, per event | `predictive_columns(draws, per_event_groups(n))`: one draw per event |
| `Predictive`, group-balanced | `predictive_columns(draws, balanced_groups(K, E, G))`: G draws, each owning E/G events of every stratum |

The `ku_group` column records each event's draw. The events of one group share every realization-scoped
value. The post-processor groups a `Predictive` pass by `ku_group` and refuses to group by the value of the
rate: a uniform-exposure catalog bootstrap gives every replicate the rate scale exactly 1, so grouping by value
would merge distinct replicates.

## Rainfall-frequency recipes

`stochastics.recipe.rainfall.generate_rainfall_frequency` lays the knowledge draws out in two knowledge-uncertainty modes (see the [rainfall-recipe guide](../guides/rainfall-recipes.md)):

- `FullUncertainty`: one draw per realization (`realizations.parquet`), the natural variability of realization r
  drawn by one generator per stream seeded from the stream's seed vector (the `stochastics-full-uncertainty-v1` layout);
- `Predictive`: one draw per event (`ku_group` equal to the event index), the natural
  variability in the `stochastics-single-pass-v1` layout.

The generator derives the configuration from its inputs: an estimated uncertain curve's served ensemble rows
(`curve_row`), a tabular curve (consumer `FrequencyCurve`, from the model's declared `FrequencyCurve` percentile
slot; `pct__FrequencyCurve` in the recipe, in both frequency recipes), an `ArealReductionSource` (consumer
`ArealReduction`), a `SeasonalitySource`, and the model's realization-cadence slots: each percentile slot's
consumer is its name without a `.Percentile` suffix, a `<prefix>.Row` row slot picks curve-ensemble variants
from `<prefix>.Uncertainty`, and any other row slot walks its weights at `<slot>.Uncertainty`.

## Storm transposition with catalog or rate uncertainty

`generate_sst_fixed_quota` accepts `catalog_uncertainty` (the year-block bootstrap) or `rate_uncertainty` (an
arrival-rate distribution), but not both.

**FullUncertainty.** For each realization:

- the catalog variant fills the design's realization state;
- the stratum masses and the rate `λ · scale` follow from the variant;
- a stratum the variant empties carries weightless, unrouted rows (status 3).

The model's own knowledge sources (a parameter ensemble, starting-pool sources, fragility and junction envelopes)
join the same draw as realization-cadence slots of its slot table, under the holder's `epistemic_scheme`: each
percentile slot takes its column of the epistemic design (`pct__<slot>`), each row slot one row from its row-pick
stream (`row__<slot>`), exactly as in the frequency recipes. They are carried in `FullUncertainty` only; see
[storm-transposition recipes](sst-recipes.md#model-held-knowledge-sources).

**Predictive.** This is a Stochastics extension.

- `knowledge_groups=G` gives G draws, each owning an equal quota of every stratum's events.
- The post-processor reads the pass as the mean of the groups' conditional annual curves.
- `refuse_predictive_knowledge=True` refuses it instead.
- The tests verify the extension by an identity: the Predictive mixture equals the FullUncertainty mean over the
  same draws, which share their masses, rates and multisets bit for bit. An independent NumPy evaluation of
  `mean_g (1 − exp(−λ_g S_g))` checks both.

## The per-event seam

A `Predictive` recipe may carry a realization-cadence `pct__`/`row__` slot value on every event only when the
model declares that it accepts one. The model sets `per_event_seam=True` on its `stochastics.random-slots`
declaration, and the recipe echoes it as `inputs.per_event_seam`. Without the seam, such a recipe is refused
with code `cadence-seam`. The flag enters the declaration's manifest and fingerprint only when it is true, so
every existing declaration keeps its bytes.

## Stream registry

`stochastics.streams.REGISTRY` lists every stream: its name, owner, cadence and condition.
`resolve(name)` returns the row that a concrete stream name matches. `PROPOSED_STREAMS` holds streams not yet
accepted into the registry (none at present); they are matched only with `include_proposed=True`.

::: stochastics.knowledge.epistemic

::: stochastics.knowledge.sources

::: stochastics.knowledge.outer_loop

::: stochastics.streams
