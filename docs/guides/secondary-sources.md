# Secondary sources in a recipe

A stochastic flood run often has more than one inflow: the primary inflow whose frequency curve drives the
event, and secondary inflows such as tributaries or regulated releases. `stochastics.recipe.secondaries` makes
every random decision a secondary needs and adds it to an existing primary recipe. The model that holds the
secondary's patterns or record applies the decision; the package never needs the secondary's flows unless it
holds the record itself. The technical reference is [Secondary sources](../reference/secondary-sources.md).

## The three sampled options

| Option | Declaration | What the recipe gains | What the model does |
|---|---|---|---|
| Copula-linked | `CopulaLinkedSecondary` | `u2__<token>`, `target__<token>`, `pattern_id__<token>`, `scale_factor__<token>`, and the secondary's own pattern summaries `recipe.secondary_patterns[<token>]` | scales its own pattern `pattern_id__<token>` by `scale_factor__<token>` |
| Seasonal block bootstrap | `SeasonalSecondary(method="block")` | `chain__secondary:<token>`, a chain in the chain table | gathers its record by the chain's indices |
| Seasonal k-nearest neighbours | `SeasonalSecondary(method="knn")` | as above | as above |
| Record knowledge uncertainty | `variant_block_steps=` on a seasonal secondary | a record variant per realization (`variant__<record_id>`) | gathers through the variant first |

An as-is secondary replays the model's own series; it needs no declaration and no column.

`<token>` is the secondary element's content token, `{64 hexadecimal characters}#{occurrence}`: the seed
identity the model declares for that element (a model may derive it from the element's content, so renaming an
element never changes its draws).

## Configure

```python
import numpy as np
from datetime import datetime

from pynumerics.copulas import GumbelCopula
from pynumerics.distributions import Gumbel
from stochastics.chains import ChainRecord
from stochastics.identity import dotnet_ticks
from stochastics.recipe import (GridDeclaration, PatternSummaryTable, Recipe, RecipeCounts,
                                RecipeManifest, SeedDeclaration)
from stochastics.recipe.secondaries import CopulaLinkedSecondary, SeasonalSecondary, add_secondaries

grid = GridDeclaration(24.0, 10, 48.0)              # daily steps, a ten-day window, a two-day critical duration

# The secondary's own hydrograph pattern summaries: peak_value is the peak-window mean flow (cfs).
patterns = PatternSummaryTable({
    "pattern_id": [0, 1], "pattern_key": ["spring", "any"], "kind": ["hydrograph"] * 2, "weight": [1.0, 2.0],
    "eligible_months": [[3 <= m <= 6 for m in range(1, 13)], [True] * 12], "peak_value": [180.0, 120.0],
    "peak_start_step": [2, 4], "value_unit": ["cfs"] * 2, "content_hash": ["1" * 64, "2" * 64]})

tributary = CopulaLinkedSecondary(
    token="a" * 64 + "#0", copula=GumbelCopula(1.5), marginal=Gumbel(400.0, 80.0),
    patterns=patterns, critical_duration_hours=48.0, basis="average_flow")

days = 4 * 365
calendar = dotnet_ticks(datetime(2000, 1, 1)) + np.arange(days, dtype=np.int64) * 864_000_000_000
flows = np.random.default_rng(3).gamma(0.6, 30.0, days)          # the regridded daily record (stand-in)
record = ChainRecord(calendar, 24.0, features=flows, record_id="creek")
creek = SeasonalSecondary(token="b" * 64 + "#0", method="knn", record=record)
```

A primary recipe comes from a generator (for example `generate_rainfall_frequency` for Mode 2) or, as here, a
hand-built volume-frequency recipe with the columns the secondary decisions read: `nonexceedance`, `month`,
`event_start` and `status`.

```python
rng = np.random.default_rng(7)
count = 12
months = np.arange(count) % 12 + 1
starts = np.array([dotnet_ticks(datetime(2001, int(m), 15)) for m in months], dtype=np.int64)
events = {
    "event_index": np.arange(count), "realization_id": np.zeros(count, np.int32),
    "event_in_realization": np.arange(count, dtype=np.int32), "stratum_id": np.full(count, -1, np.int32),
    "weight": np.full(count, 1 / count), "log_weight": np.zeros(count), "status": np.zeros(count, np.int8),
    "month": months.astype(np.int8), "event_start": starts, "year_id": np.full(count, -1, np.int32),
    "block_id": np.full(count, -1, np.int32), "draw_id": [None] * count,
    "nonexceedance": rng.random(count), "magnitude": np.ones(count), "areal_factor": np.ones(count),
    "target": np.ones(count), "pattern_id": np.zeros(count, np.int32), "scale_factor": np.ones(count)}
manifest = RecipeManifest("volume-frequency", "PointEstimate", "fixed-quota-event", "unnormalized",
                          RecipeCounts(1, count), grid, SeedDeclaration("stochastics-single-pass-v1", master_seed=4242),
                          "stochastics", "example")
primary = Recipe.build(manifest, events, patterns=patterns)
```

## Run

```python
recipe = add_secondaries(primary, [tributary, creek])
```

`add_secondaries` returns a new validated recipe; the primary is unchanged. Write it with
`stochastics.recipe.parquet.write_recipe` like any recipe.

A copula-linked secondary's pattern summaries become a member of the recipe, `recipe.secondary_patterns`, keyed
by its token: `pattern_id__<token>` indexes that table, not the primary `patterns` table, so the secondary's
hydrograph set may be larger or smaller than the primary's. The written recipe stores each table beside
`patterns.parquet` as `secondary-patterns-<64 hexadecimal characters>-<occurrence>.parquet` (the token with `#`
written as `-`), recorded in `recipe.json` under `members` as `secondary_patterns:<token>`. Its content SHA-256 is
also recorded under `configuration.secondaries.declarations.<token>.pattern_table_sha256`, so the decisions'
fingerprint binds the table. A recipe with no copula-linked secondary has no such member and no such file.

## Interpret

```python
e = recipe.events()
token = "a" * 64 + "#0"
e[f"u2__{token}"]            # the secondary's conditional non-exceedance probability
e[f"target__{token}"]        # its target mean flow over its critical duration (cfs)
e[f"pattern_id__{token}"]    # the pattern of its own set to scale
e[f"scale_factor__{token}"]  # target / pattern peak-window mean flow
own = recipe.secondary_patterns[token]               # the secondary's pattern summaries pattern_id__ indexes
own["pattern_key"][e[f"pattern_id__{token}"][0]]     # the key of the first event's pattern

chain_id = e["chain__secondary:" + "b" * 64 + "#0"][0]
indices = recipe.chains.chain(int(chain_id))   # record steps that fill the event window, in order
window = flows[indices]                        # what the record holder writes into the event window
```

`stochastics.apply.secondaries` writes these windows for you: `write_copula_secondary_event` scales the
secondary's own prepared hydrograph and `write_seasonal_secondary_event` gathers its series through the chain and any
record variant ([Secondary sources](../reference/secondary-sources.md#applying-the-decisions)).

A chain reference of -1 marks an event that is not routed (skipped mass or zero mass). With record knowledge
uncertainty, a chain indexes positions of the realization's record variant: the record steps are
`variant[indices]`, where `variant = recipe.chains.chain(variant_id)` and `variant_id` is
`recipe.realizations["variant__<record_id>"][r]` in a FullUncertainty recipe, or the event's
`variant__<record_id>` column in a Predictive recipe (which then also carries `ku_group`).

## Seasonal chains

| | |
|---|---|
| Copula-linked draws | the streams `Secondary:<token>.Conditional` and `.Patterns` |
| Seasonal chains | one shared chain for every seasonal secondary |
| kNN kernel | Lall-Sharma 1/j, equal distances share the kernel mass, k = round(sqrt(n)) |
| Month window | the event month plus or minus 1 (declare `month_tolerance` to change it) |
| Streams | `Chain:secondary`, `Chain:secondary.Variant` (serial over routed events or draws) |

One shared chain keeps every seasonal secondary on the same historical dates, so their joint behaviour (a storm
hitting two tributaries at once) is preserved. Every seasonal secondary must therefore declare the same record (equal fingerprints), method and
settings: the shared chain is one decision. The record carries every site's features for the kNN distance (for
example one column per tributary); each model gathers its own series by the shared indices.

## Refusals

| Situation | Error |
|---|---|
| A token that is not `{64 hex}#{n}`, an unknown method, a block bootstrap without `block_steps`, a tolerance above 5 | `ValueError` at declaration |
| A copula dependence parameter outside the family's range, Student-t with 2 or fewer degrees of freedom, invalid marginal parameters | `ValueError` at declaration |
| A copula-linked secondary on a recipe whose design is not `volume-frequency` | `ValueError`: it conditions on the flow-based primary event |
| Record knowledge uncertainty on a PointEstimate recipe | `ValueError` |
| Seasonal secondaries that differ in record, method or settings | `ValueError`: one shared chain |
| A record step other than the model step; a kNN record without features | `ValueError` |
| A seasonal series holding a missing flow (NaN) the event gathers, or, with the `record`, at any valid step (`write_seasonal_secondary_event`) | `ValueError`: a missing flow would be read as zero |
| A secondary pattern set in other flow units than the grid's | `ValueError` |
| A secondary token the recipe already carries, or a stream the recipe already records | `ValueError` |
| An empty month pool (no eligible pattern, no record step of the season) | `ValueError` naming the month |

Building or reading a recipe checks its stored secondary pattern summaries (`RecipeValidationError`, whose `code`
names the rule):

| Situation | Code |
|---|---|
| A `pattern_id__<token>` column, or a declaration recording `pattern_table_sha256`, without that token's table (for example a recipe written before the member existed) | `secondary-patterns-missing` |
| A `pattern_id__<token>` value beyond the rows of the token's table | `pattern-reference` |
| A stored table other than the one `configuration.secondaries.declarations.<token>.pattern_table_sha256` records | `input-fingerprint` |
| A stored table that no `pattern_id__` column indexes | `secondary-patterns-unused` |
| A key that is not a content token, a value that is not a `PatternSummaryTable`, or an empty table | `secondary-patterns` |
| A member file other than the token's `secondary-patterns-...parquet`, or one whose metadata names another member | `member-metadata` |

## Limits

- A recipe written before the secondary pattern member existed that carries `pattern_id__<token>` columns is
  refused (`secondary-patterns-missing`); regenerate it with `add_secondaries`. Recipes without copula-linked
  secondaries read and write exactly as before.
- The copula parameters are fixed across realizations (a copula parameter ensemble is not offered).
- The seasonal secondaries read only the record's calendar and features; the record holder regrids its series to
  the model step first.
