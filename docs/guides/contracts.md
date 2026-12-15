# Reading the interchange contracts

Stochastics and the models it serves exchange files, not objects: a model in C#, Fortran or Python reads and
writes the same Parquet and JSON. This guide explains, for someone writing such a model or a tool around one,
what each contract carries, who writes it, how the files name each other, and what a reader must refuse. The
normative text, with every column type and rule, is in the [data contracts](../contracts.md); this page links
each section and never replaces it.

## The contracts and who writes them

| Contract | Identifier | Written by | Read by | Normative text |
|---|---|---|---|---|
| Forcing units | `stochastics.forcing-units` 1.0 | the data holder (the party holding the model inputs) | Stochastics, the model | [Section 32.1](../contracts.md#321-forcing-units-stochasticsforcing-units-10) |
| Pattern summary | `stochastics.pattern-summary` 1.0 | the data holder | Stochastics | [Section 32.2](../contracts.md#322-pattern-summary-stochasticspattern-summary-10) |
| Prepared storm patterns | `stochastics.patterns` 1.0 | the data holder | the model, or Stochastics when it applies the recipe | [Section 33](../contracts.md#33-prepared-storm-patterns-stochasticspatterns-10) |
| Random slots | `stochastics.random-slots` 1.0 | the model | Stochastics | [Section 32.3](../contracts.md#323-random-slots-stochasticsrandom-slots-10) |
| Event recipe | `stochastics.recipe` 1.0 | Stochastics | the model, the post-processor | [Section 30](../contracts.md#30-event-recipe-stochasticsrecipe-10) |
| Chains | the `chains.parquet` member and `chain__` columns of a recipe | Stochastics | the model | [Sections 30.2 and 30.4](../contracts.md#304-side-tables) |
| Routed responses | `stochastics.responses` 1.0 | the model | the post-processor | [Section 31](../contracts.md#31-routed-responses-stochasticsresponses-10) |
| Frequency-curve results | `stochastics.results.frequency-curves` 1.5 | the post-processor | studies, viewers, plugins | [Sections 12.4 to 12.6](../contracts.md#126-revision-15-the-storm-rate-interval-and-the-parametric-refit-band) |

The [stochastic workflow guide](stochastic-workflow.md) shows the order in which they are produced. The
Python classes are `stochastics.contracts` (the standalone documents; [reference](../reference/standalone-contracts.md)),
`stochastics.recipe` and `stochastics.responses` ([reference](../reference/recipe.md)) and
`stochastics.postprocess.results` ([reference](../reference/postprocess.md)); the revision 1.2 results of the
storm-transposition drivers are `stochastics.results` ([reference](../reference/results.md)).

## How the files name each other

Every link between two contracts is a SHA-256 recorded on one side and recomputed on the other, so a reader can
tell that a file belongs with another without trusting file names:

| Identity | Computed from | Recorded in |
|---|---|---|
| `grid_fingerprint` | the canonical JSON of the seven grid fields | the forcing units, the pattern summary, the archive, the recipe's `grid` and `inputs` |
| `unit_table_fingerprint` | the canonical content stream of the forcing-unit rows ([Section 30.7](../contracts.md#307-content-hashes)) | the forcing units, the pattern summary, the recipe's `inputs` |
| `pattern_table_sha256` | the content stream of the pattern-summary rows | the pattern summary, the recipe's `inputs` |
| pattern `content_hash` | `stochastics.pattern.v1`: the grid and unit fingerprints, then the prepared depths | each pattern-summary row |
| `slot_table_sha256` | the content stream of the slot rows | the random slots, the recipe's `inputs` |
| `model_configuration_hash` | the model's own configuration digest | the random slots and the recipe's `inputs` (optional; a replaying model checks it) |
| `recipe_fingerprint` | the canonical JSON of the recipe's decision fields | the recipe, every member's Parquet metadata, the responses' metadata, the results' metadata |
| `events_sha256` | the joined event table's columns | the results' metadata |

Content hashes are taken over a canonical byte stream, not over the Parquet file, so two writers produce the
same identity for the same rows. The documents also carry a `document_fingerprint` that ignores the producer's
provenance fields, so two builds of one producer write one fingerprint for equal content.

## What each contract carries

**Forcing units.** One row per unit in the holder's declared order: `unit_id`, `name`, `kind` (`subbasin`,
`source`, `reservoir_pool` or `record_series`), `area` and `area_fraction` (sub-basins only; the fraction is the
area over the declared-order sum, bit for bit), and an optional WKB geometry with its CRS. The units are the
coordinate system of every forcing array: a prepared depth array is indexed by unit in this order.

**Pattern summary.** One row per prepared pattern: `pattern_id`, `pattern_key`, `kind` (`storm`, or
`hydrograph` for flow patterns), the selection `weight`, the twelve `eligible_months`, the `peak_value` (the
pattern's peak critical-duration value; for a storm, the earliest maximal critical-duration basin-average
depth) and its `peak_start_step`, the `value_unit` (`in` or
`mm` for storms under `USCustomary` or `Metric`, `cfs` or `m3/s` for hydrographs) and the `content_hash` of the
prepared values. A generator scales a pattern by `target / peak_value`; it never sees the values themselves.

**Random slots.** One row per model-held random input: the model's exact `slot` name (compared byte for
byte, never interpreted), its `kind`, its `cadence`, an optional comonotonic `group` (slots of one group share
one column of values) and, for a row slot, `row_count` and `row_weights`. The recipe carries one column per slot:

| Kind | Recipe column | Values |
|---|---|---|
| `uniform` | `u__<slot>` | in (0, 1); the model inverts it through its own distribution |
| `seed` | `seed__<slot>` | an integer of at least 1; the model seeds its own generator |
| `percentile` | `pct__<slot>` | in [1e-12, 1 − 1e-12]; an epistemic percentile of an uncertain curve |
| `row` | `row__<slot>` | a row of an ensemble, below `row_count` |

Event-cadence slots sit in the event rows. Realization-cadence slots sit in `realizations.parquet` under
`FullUncertainty`, and in the event rows under `Predictive` only when the model declares `per_event_seam`.

**Event recipe.** A directory: `recipe.json` (the manifest, written last), the event chunks
`events-NNNNN.parquet`, and the side tables `realizations`, `strata`, `chains`, `patterns`, `units` and `slots`.
Each event row has `event_index` (the join key), `realization_id`, `stratum_id`, `weight`, `log_weight`,
`status`, `month` and `event_start`, and the design's columns. The status says how the event enters the curve:

| `status` | Meaning | Routed |
|---|---|---|
| 0 | route | yes |
| 1 | skipped mass: non-exceeding probability outside every stratum (a frequent event below `skip_event_aep`) | no |
| 2 | skipped draw: a sampled non-exceeding event that keeps its stratum (below a storm-transposition minimum depth) | no |
| 3 | zero mass: weight 0 (an empty band of a catalog bootstrap) | no |

The manifest names the `design`, the `mode` (`PointEstimate`, `Predictive`, `FullUncertainty`), the
`weight_scope` that says how weights are read, the seeds and streams, and every input identity. Each design
admits only its own scopes ([Section 30.3](../contracts.md#303-designs-scopes-and-modes)).

**Chains.** A resampled-record design writes each chain once in `chains.parquet` (`chain_id`, `offset`,
`length` and `source_index`, the record indices in order) and references it from the events through
`chain__<role>` columns (`primary`, `met`, or `secondary:<token>`; -1 for none) and from `Predictive` events
through `variant__<record_id>`. The model gathers its record values at the indices; it never redraws them.

**Routed responses.** One row per (event, target): `event_index`, `realization_id`, `target_id`
(for example `<element>/<output type>`, or `<element>/<variable>` for HEC-HMS), `value`, `status` (0 routed, 1
not routed, 2 failed) and optional `aux__<name>` audit columns, with the recipe fingerprint, the model and its
identity, and each target's `units` and `harvest` rule in the metadata. A wide twin with one `value__<target>`
column per target is accepted. [Section 31.1](../contracts.md#311-the-join) defines how the join assigns each
cell its channel.

**Frequency-curve results 1.3.** The curves of every target on two axes (`aep-at-level`, `level-at-aep`),
with the Monte Carlo error, effective sample size, uncertainty limits and flags, and metadata naming the
measure, the uncertainty method, the grids, the event table and the recipe fingerprint. The
[post-processor guide](postprocess.md#interpreting-the-results) explains how to read them.

## A worked example

A data holder declares one sub-basin, one prepared storm and one model-held uniform slot, and exchanges them as
documents:

```python
import tempfile
from pathlib import Path

import numpy as np

from stochastics.contracts import ForcingUnitsDocument, PatternSummaryDocument, RandomSlotsDocument
from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import Gumbel
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RandomSlotTable
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.responses import ResponseMetadata, RoutedResponses, join
from stochastics.sampling.stratify import MagnitudeStratification

grid = GridDeclaration(time_step_hours=1.0, window_steps=4, critical_duration_hours=2.0)
units = ForcingUnitTable({
    "unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [12.0], "area_fraction": [1.0],
    "declared_order": [0], "geometry": [None], "crs": [None],
})
patterns = PreparedStormPatterns(grid, units, [[[0.5, 1.0, 0.3, 0.0]]], pattern_keys=["single"],
                                 weights=[1.0], eligible_months=[[True] * 12])
slots = RandomSlotTable({
    "slot": ["ReservoirStart"], "kind": ["uniform"], "cadence": ["event"], "group": [None],
    "row_count": [-1], "row_weights": [[]],
})
producer = {"name": "contracts-guide", "version": "1.0"}
workspace = tempfile.TemporaryDirectory()
exchange = Path(workspace.name)
ForcingUnitsDocument(grid, units, producer).write(exchange / "units")
PatternSummaryDocument.from_prepared(patterns, producer).write(exchange / "summary")
RandomSlotsDocument(slots, producer).write(exchange / "slots")
```

Stochastics reads the documents (each read recomputes and checks every digest), decides against them, and
writes the recipe. `check_recipe` confirms that the recipe names exactly these units, patterns and slots:

```python
unit_document = ForcingUnitsDocument.read(exchange / "units")
summary = PatternSummaryDocument.read(exchange / "summary", units=unit_document)
slot_document = RandomSlotsDocument.read(exchange / "slots")
recipe = generate_rainfall_frequency(
    curve=FrequencyCurve.from_distribution(Gumbel(2.0, 0.5), "PrecipitationDepth", "USCustomary", 2.0),
    magnitude=MagnitudeStratification(0.001, 0.9, 3), grid=grid, patterns=summary.summary,
    units=unit_document.units, events_per_bin=2, master_seed=7, seasonality=[1.0] * 12, slots=slot_document,
)
for document in (unit_document, summary, slot_document):
    document.check_recipe(recipe)
write_recipe(exchange / "recipe", recipe)
recipe = read_recipe(exchange / "recipe")
events = recipe.events()
print(recipe.manifest.design, recipe.manifest.weight_scope, recipe.manifest.seeds.stream_layout)
print([name for name in events.columns if "__" in name])
print(events["status"].tolist(), events["stratum_id"].tolist())
print(np.round(events["weight"], 4).tolist())
print(recipe.strata["mass"].round(4).tolist())
print(recipe.manifest.inputs["slot_table_sha256"] == slot_document.slots.content_sha256)
```

```text
rainfall-frequency fixed-quota-event stochastics-single-pass-v1
['u__ReservoirStart']
[0, 0, 0, 0, 0, 0] [0, 0, 1, 1, 2, 2]
[0.2849, 0.2849, 0.1895, 0.1895, 0.0256, 0.0256]
[0.5697, 0.379, 0.0512]
True
```

Each stratum's two events share its mass; the end strata also carry the probability outside the stratified
range, so the weights sum to one. The model draws its starting pool from `u__ReservoirStart`, routes, and returns
its responses; one routing failed. The join gives every cell its channel (0 routed, 1 missing):

```python
responses = RoutedResponses.from_wide(
    ResponseMetadata(recipe.manifest.fingerprint, "my-model", "my-model 2.1",
                     {"Outlet/Flow": {"units": "cfs", "harvest": "peak"}}, "contracts-guide", "1.0"),
    {"event_index": events["event_index"], "realization_id": events["realization_id"],
     "value__Outlet/Flow": [410.0, 455.0, 820.0, 760.0, np.nan, 1990.0], "status": [0, 0, 0, 0, 2, 0]},
)
joined = join(recipe, responses)
print(joined.targets, joined.channel[:, 0].tolist())
workspace.cleanup()
```

```text
('Outlet/Flow',) [0, 0, 0, 0, 1, 0]
```

## What a reader refuses

Every refusal raises `stochastics.recipe.RecipeValidationError` (a `ValueError`) or
`stochastics.responses.ResponsesValidationError` (the same class), with a stable `code`:

| Area | Codes |
|---|---|
| Identity of a file | `contract` (another contract or major version), `manifest`, `fingerprint`, `grid`, `member-missing`, `member-digest`, `member-metadata` |
| Recipe rows | `column-missing`, `column-domain`, `column-unknown`, `event-index`, `weight-sum`, `strata-mass`, `chain-reference`, `chain-csr`, `chunking` |
| Modes and slots | `cadence`, `cadence-seam`, `ku-group`, `slot-undeclared`, `slot-kind`, `slot-stream-collision`, `slot-group` |
| Documents | `unit-table`, `pattern-table`, `slot-table`, `pattern-hash`, `pattern-peak`, `area-fraction`, `value-unit`, `peak-window`, `binding` |
| Responses and the join | `metadata`, `wide-layout`, `recipe-mismatch`, `target-unknown`, `event-unknown`, `realization-mismatch`, `duplicate-response`, `status-conflict`, `response-missing` |
| Results 1.5 | a `ValueError` for a table that is not the 1.3 schema, for missing metadata (including the storm-rate and parent-refit products' required keys) or for the event-scale Beta keys, and a reader refusal for another contract or major version |

Readers also ignore what they do not know: unknown manifest fields and unknown columns within a major version
are skipped, so a 1.x reader reads a later 1.y file.

## Limits

- The contracts fix what crosses between programs, not how a model applies it: a model's own inversion of a
  uniform slot or its routing is outside them.
- The results contract keeps its `stochastics.results.frequency-curves` identifier for compatibility; revision
  1.5 is written only by the post-processor (1.3's table with annual-scale Beta metadata and the storm-rate and
  parent-refit products), and revisions 1.2 to 1.4 remain readable.
