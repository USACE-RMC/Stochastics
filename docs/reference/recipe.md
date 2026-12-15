# Event recipes and routed responses

The formulation, its assumptions and the verification record are on the technical reference page [Rainfall-frequency recipes (Mode 2)](../technical-reference/rainfall-frequency.md).

PointEstimate rainfall recipes may additionally carry versioned source-table
documents in manifest inputs: `frequency_point_mean_document` is the exact
stored expected-probability curve (`stochastics.recipe.stored-point-mean` 1.0);
`frequency_point_table` is a native uncertain table's exact co-monotonic median
(`stochastics.recipe.stored-point-table` 1.0). These additive documents do not
change recipe schema 1.0 or historical digest-only recipes. Each binds the source
canonical content and exact interpolation nodes; the mean document also retains
the stored ensemble digest for provenance without transferring parameter rows.

`StoredPointMean.to_document/from_document` and
`StoredPointMedian.to_document/from_document` preserve these representations.
`stochastics.apply.frequency` applies owner Numerics quantiles and validates
supplied magnitude/skip decisions without deriving seeds or changing draws.
Probabilities must lie within their declared magnitude stratum's existing
inclusive bounds. Exact endpoints are accepted without tolerance or clamping;
cross-bin depth/target/scale replacements are refused even when internally
consistent and carrying the original stratum weights.

An **event recipe** (contract `stochastics.recipe` 1.0, [Section 30](../contracts.md#30-event-recipe-stochasticsrecipe-10))
carries every sampling decision of a stochastic run: one row per event with its stratum, weight, status, month
and window start, and the design's decisions (magnitude and areal factor, pattern and scale factor, storm,
placement and multiplier, chain references, and the uniforms, seeds, percentiles and rows of model-held random
inputs), plus the values constant within a realization, the stratum masses, the resampled-record chains and the
tables the decisions were made against. A model routes the rows and returns **routed responses** (contract
`stochastics.responses` 1.0, [Section 31](../contracts.md#31-routed-responses-stochasticsresponses-10)); the
join on the positional `event_index` yields the event table a frequency post-processor assembles from.

<!-- snippet: skip reads a recipe and responses written by a run -->
```python
from stochastics.recipe import Recipe, RecipeManifest
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.responses import join
from stochastics.responses.parquet import read_responses

recipe = read_recipe("run/recipe")                     # every digest and the fingerprint checked
responses = read_responses("run/model.responses.parquet")
events = join(recipe, responses)                       # one row per event, one column per target
events.values, events.weight, events.channel           # the assembler channel of each cell
```

Every table is a frozen struct of read-only NumPy arrays; constructing one checks its own rules, and
constructing a `Recipe` checks the rules that span tables. A violated rule raises `RecipeValidationError`
(a `ValueError`) whose `code` names the rule, for example `weight-sum`, `strata-mass`, `chain-reference`,
`slot-undeclared` or `cadence`. Writing a recipe twice with the same pyarrow version reproduces every file byte
for byte; each table also has a canonical content SHA-256 that does not depend on the Parquet writer.

**Views.** `stochastics.recipe.views.to_event_manifest` derives the event manifest of Section 10 from one
realization of a storm-transposition recipe; a recipe captured from a model's event log
(`recipe_from_sst_event_log`) gives exactly the manifest `stochastics.results.manifest_from_event_log` builds
from that log. `recipe_from_sst_product` and `to_sst_product` convert the arrays of the Section 28 sampling
products to and from recipes without loss.

**Rainfall-frequency generation.** `stochastics.recipe.rainfall.generate_rainfall_frequency` emits
the decisions of all three driver modes for prepared storm patterns, all four within-bin rules and both scaling
modes: `PointEstimate` and `Predictive` in the `stochastics-single-pass-v1` layout, `FullUncertainty` in the
`stochastics-full-uncertainty-v1` layout, the knowledge draws from `stochastics.knowledge`.
It records the actual loaded Numerics assembly identity, identifies the frequency curve by its Stochastics
content hash (with the stored ensemble's digest for an uncertain curve), and records holder-declared
full-uncertainty level grids in the manifest's `assembly` block (`RecipeManifest.level_grids`).
`stochastics.patterns.PreparedStormPatterns`
summarizes holder-prepared grids and `stochastics.apply.write_rainfall_event` applies a stored decision
without sampling. See the [worked guide](../guides/rainfall-recipes.md) for supported inputs and refusals.

**Grid and frequency conventions.** A grid's `critical_duration_hours / time_step_hours` (and a secondary source's
critical duration over the grid step) is accepted within 1e-6 relative of a whole number of at least one; the critical step count is that whole number (`GridDeclaration.critical_steps`, rounded, never
truncated). A frequency curve's tabular inverse must cover the probability of every routed event; an event the
skip rule leaves unrouted needs no coverage and takes the table's end node
(`stochastics.apply.frequency.frequency_magnitudes(..., skipped=...)`).

**Arrival-model and per-year layouts.** `lay_years` draws from the given water years in ascending order, whatever
order they are given in, so the years laid do not depend on the order. `add_initial_conditions(per_year=True)` on a
water-year-coupled recipe checks the recorded synthetic water-year hash (`water_year_draw`) against the years it
draws and refuses a mismatch; its state-pool fallback reads a pool day anchored in the event's water year
([Section 30.11](../contracts.md#3011-coherent-event-dates-and-record-read-initial-conditions)).

**Remaining designs.** Resampled-record chain generation is not provided by these generators; the secondary
sources of a rainfall recipe are added afterwards, by `stochastics.recipe.secondaries.add_secondaries`. A storm-transposition recipe can still be captured from a model's
exported event log.

## Prepared rainfall patterns and decisions
::: stochastics.patterns

::: stochastics.recipe.rainfall

::: stochastics.apply

## stochastics.recipe
::: stochastics.recipe.model

::: stochastics.recipe.schema

## stochastics.recipe.point_table

::: stochastics.recipe.point_table

## stochastics.recipe.sampling_plan

The binding of a fixed sampling plan to a generator's inputs; the guide is
[Fixed sampling plans](../guides/sampling-plans.md).

::: stochastics.recipe.sampling_plan

::: stochastics.sampling.plan

::: stochastics.sampling.jobs

## stochastics.recipe.parquet
::: stochastics.recipe.parquet

## stochastics.recipe.slices
::: stochastics.recipe.slices

## stochastics.recipe.views
::: stochastics.recipe.views

::: stochastics.recipe.watershed

## stochastics.responses
::: stochastics.responses.model

::: stochastics.responses.join

::: stochastics.responses.parquet

::: stochastics.responses.legacy
