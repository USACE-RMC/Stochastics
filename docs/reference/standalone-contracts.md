# Standalone interchange contracts

A recipe embeds the tables its decisions were made against. The same tables also travel on their own, so that
a model can declare its forcing units, its pattern summaries, its prepared patterns and its random slots before
any recipe exists, and so that a recipe and its inputs name each other by fingerprint. Four contracts serve
this, in `stochastics.contracts`:

| Contract | Class | Form | Identity it shares with a recipe |
|---|---|---|---|
| `stochastics.forcing-units` 1.0 | `ForcingUnitsDocument` | `forcing-units.json` + `units.parquet` | `unit_table_fingerprint` = `inputs.unit_table_fingerprint` |
| `stochastics.pattern-summary` 1.0 | `PatternSummaryDocument` | `pattern-summary.json` + `patterns.parquet` | `pattern_table_sha256` = `inputs.pattern_table_sha256`; each row's `content_hash` is `stochastics.pattern.v1` |
| `stochastics.patterns` 1.0 | `PatternsArchive` | one deterministic `.npz` | the summary it recomputes from `prepared.npy` |
| `stochastics.random-slots` 1.0 | `RandomSlotsDocument` | `random-slots.json` + `slots.parquet` | `slot_table_sha256` = `inputs.slot_table_sha256` |

<!-- snippet: skip needs a study's prepared storm patterns and recipe -->
```python
from stochastics.contracts import ForcingUnitsDocument, PatternsArchive, PatternSummaryDocument, RandomSlotsDocument

producer = {"name": "my-model.export", "version": "1.2"}
units = ForcingUnitsDocument(prepared.grid, prepared.units, producer)
units.write("exchange/units")
PatternSummaryDocument.from_prepared(prepared, producer).write("exchange/summary")
PatternsArchive(prepared, producer).write("exchange/patterns.npz")

summary = PatternSummaryDocument.read("exchange/summary", units=ForcingUnitsDocument.read("exchange/units"))
archive = PatternsArchive.read("exchange/patterns.npz", units=units, summary=summary)
summary.check_recipe(recipe)            # the recipe was decided against exactly these patterns
```

**Identity.** The three tables are the recipe's own `ForcingUnitTable`, `PatternSummaryTable` and
`RandomSlotTable`, so their content SHA-256 is the canonical table stream of contracts Section 30.7 and does not
depend on the Parquet writer. A summary computed from `stochastics.patterns.PreparedStormPatterns` is that object's
own summary table, with each pattern hashed under `stochastics.pattern.v1` (the 64-character grid fingerprint, the
64-character unit-table fingerprint, then the little-endian float64 depths in unit and step order), so recipes
that already record these identities stay valid unchanged. Every manifest also records a
`document_fingerprint`, the SHA-256 of its canonical JSON without its file records and with the producer reduced
to its `name`. The producer's other fields (a version, a build SHA-256) are provenance: they are written in the
manifest but do not enter the fingerprint, so two builds of one producer give one fingerprint for equal content.

**The archive.** `PatternsArchive.read` rebuilds the prepared patterns from `prepared.npy` and the recorded grid
and units, and refuses the archive unless their summary reproduces every recorded content hash, peak value and
peak start bit for bit. The `values` and `offsets` members hold the source series: the prepared grids themselves,
or the raw storm pattern templates of contracts Section 24 they were prepared from (pass `sources=`). Converting
raw templates into prepared grids is not part of this version; an archive records both and checks that they
describe the same patterns, keys, weights, months, units and depth unit.

**Random slots.** Slot names are the model's exact stream names, content tokens included, stored and compared byte
for byte; the package derives streams from them and never interprets a token. Slots of one comonotonic group
share one column of values, so they must share kind, cadence and row count.

**Refusals.** Every rule raises `stochastics.recipe.RecipeValidationError` (a `ValueError`) whose `code` names
it, with the recipe's codes where the rule is the recipe's:

| Code | Refused |
|---|---|
| `contract` | another contract identifier or major version, in the manifest or a member |
| `manifest` | a manifest that is not a JSON object, lacks a field, or holds a malformed producer or digest |
| `member-missing`, `member-digest`, `member-metadata`, `member-shape`, `archive` | a missing, altered or foreign member; an archive without exactly its four members |
| `fingerprint` | a manifest whose decision fields do not reproduce its `document_fingerprint` |
| `grid` | a grid declaration that does not reproduce its `grid_fingerprint` |
| `unit-table`, `pattern-table`, `slot-table` | a recorded table fingerprint that is not the table's content SHA-256 |
| `pattern-hash`, `pattern-peak`, `pattern-kind` | prepared grids that do not reproduce the recorded summary; a hydrograph pattern in a storm archive |
| `source` | source series that do not describe the prepared patterns |
| `binding` | a forcing-units, summary or recipe that names another grid, unit table, pattern table, slot table or model configuration |
| `empty`, `area-fraction`, `value-unit`, `peak-window`, `slot-group` | an empty table; an area fraction other than area over the declared-order total; a value unit or peak window that does not fit the grid; an inconsistent comonotonic group |

## stochastics.contracts
::: stochastics.contracts.forcing_units

::: stochastics.contracts.pattern_summary

::: stochastics.contracts.patterns

::: stochastics.contracts.random_slots
