# The stochastic workflow, end to end

Stochastics makes every sampling decision of a stochastic flood-frequency run and leaves the routing to a
model. A run has four stages, and each hand-over between them is a published contract:

| Stage | Who | What crosses to the next stage |
|---|---|---|
| 1. Inputs | the data holder (Stochastics, a model, a study team) | frequency curves, prepared storm patterns and their summaries, forcing units, storm catalogs, records, the model's random-slot declaration |
| 2. Recipes | Stochastics | an event recipe (`stochastics.recipe` 1.0): one row per event with every decision |
| 3. Any model | HEC-HMS, HEC-RAS, SWMM, an academic model | routed responses (`stochastics.responses` 1.0): one value per event and recording target |
| 4. Post-processor | Stochastics | frequency curves with errors and uncertainty (results 1.5) |

The model never draws a random number that changes the sampling design, and Stochastics never routes. Every
contract is described for readers in [Reading the interchange contracts](contracts.md); the normative text is
in the [data contracts](../contracts.md). This page walks through the stages with one small example that runs
as written; a synthetic function stands in for the routing model.

## 1. Inputs

**Frequency curves.** A rainfall-frequency recipe needs a precipitation-depth curve for the critical duration
(`stochastics.frequency.curve.FrequencyCurve`, contract [Section 26](../contracts.md#26-frequency-curve-stochasticsfrequencycurve-10)),
in the grid's unit system and duration. A point-depth curve also needs an areal-reduction factor; a
basin-average curve refuses one. The [precipitation-frequency guide](precipitation-frequency.md) builds curves
from Atlas 14; a curve can also come from a fitted distribution, an RMC.Numerics parameter ensemble, or a stored
expected-probability table (`StoredPointMean`).

**Prepared storm patterns.** The data holder prepares each storm on the routing grid: a
`GridDeclaration` (time step, window length, critical duration, unit system), a `ForcingUnitTable` (the
sub-basins in declared order, their areas and area fractions) and one array of incremental depths per pattern,
unit and step (`stochastics.patterns.PreparedStormPatterns`). The **pattern summary** derived from them holds
what the sampler needs and nothing more: each pattern's weight, eligible months, peak critical-duration depth,
peak start step and content hash. The generator decides against the summary; the model, which holds the grids,
applies the decision. Prepared patterns, summaries and forcing units also travel as standalone documents
([Standalone interchange contracts](../reference/standalone-contracts.md)).

**Storm catalogs.** Storm-transposition designs sample storms and placements from a `StormCatalog` with its
response kernels ([SST events](sst-events.md), [storm catalogs](../reference/catalog.md)).

**Records.** Resampled-record designs and secondary sources draw date indices into observed records: AORC basin
series for any basin, USGS gauges, GHCN stations or CSV files ([Records for date-index chains](chain-records.md)).

**The model's random slots.** A model that owns randomness of its own (a reservoir starting pool, a fragility
curve, a parameter row) declares those inputs as **random slots** (`stochastics.random-slots` 1.0): each slot's
exact name, kind (`uniform`, `seed`, `percentile` or `row`), cadence (`event` or `realization`) and comonotonic
group. Stochastics draws the values and writes them into the recipe; the model reads them and never re-derives
the stream.

The example has two sub-basins and two prepared storms, the second eligible only from June to September:

```python
import tempfile
from pathlib import Path

import numpy as np

from stochastics.apply import write_rainfall_event
from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import GeneralizedExtremeValue
from stochastics.patterns import PreparedStormPatterns
from stochastics.postprocess import measures, results
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.responses import ResponseMetadata, RoutedResponses
from stochastics.responses.parquet import read_responses, write_responses
from stochastics.sampling.stratify import MagnitudeStratification

grid = GridDeclaration(time_step_hours=1.0, window_steps=6, critical_duration_hours=3.0)
units = ForcingUnitTable({
    "unit_id": ["upper", "lower"], "name": ["Upper", "Lower"], "kind": ["subbasin", "subbasin"],
    "area": [30.0, 10.0], "area_fraction": [0.75, 0.25], "declared_order": [0, 1],
    "geometry": [None, None], "crs": [None, None],
})
patterns = PreparedStormPatterns(
    grid, units,
    [[[0.2, 0.6, 1.0, 0.4, 0.1, 0.0], [0.1, 0.5, 0.9, 0.5, 0.2, 0.0]],
     [[0.0, 0.1, 0.3, 1.2, 0.8, 0.2], [0.0, 0.2, 0.4, 1.0, 0.9, 0.3]]],
    pattern_keys=["front-loaded", "late-peak"], weights=[0.6, 0.4],
    eligible_months=[[True] * 12, [month in (5, 6, 7, 8) for month in range(12)]],
)
curve = FrequencyCurve.from_distribution(
    GeneralizedExtremeValue(2.0, 0.6, -0.1), "PrecipitationDepth", "USCustomary", 3.0)
```

The curve is a basin-average 3-hour depth in inches; the areas are in square miles.

## 2. Recipes

A recipe is the complete list of decisions: one row per event with its stratum, weight, status, month and
window start, and the design's own columns. Writing it to a directory and reading it back checks every digest
and the `recipe_fingerprint`; two recipes with the same fingerprint are the same decisions.

### Mode 2 rainfall frequency

`stochastics.recipe.rainfall.generate_rainfall_frequency` stratifies the curve's probability range
(`MagnitudeStratification`), draws `events_per_bin` probabilities in every bin, reads the depth
`target = F⁻¹(p) · ARF`, samples a month from the seasonality and a pattern eligible in that month, and records
the scale factor `target / peak_value` of the chosen pattern. The first and last bins also carry the probability
mass outside `[min_aep, max_aep]`, so the weights of a realization sum to one. The full list of inputs,
refusals and limits is in the [rainfall-frequency recipes guide](rainfall-recipes.md).

```python
recipe = generate_rainfall_frequency(
    curve=curve, magnitude=MagnitudeStratification(1e-4, 0.99, 10), grid=grid,
    patterns=patterns.summary, units=units, events_per_bin=20, master_seed=20261022,
    seasonality=[0, 0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 0],
)
events = recipe.events()
print(recipe.manifest.design, recipe.manifest.mode, recipe.manifest.weight_scope, len(events["event_index"]))
```

```text
rainfall-frequency PointEstimate fixed-quota-event 200
```

Each row carries `nonexceedance`, `magnitude`, `areal_factor`, `target`, `pattern_id` and `scale_factor`. The
same generator emits the driver's two knowledge-uncertainty modes, `FullUncertainty` (with `realizations=R`)
and `Predictive`, with the knowledge sources described below; section 5 runs one.

### Storm transposition

`stochastics.recipe.sst` turns storm-transposition draws into recipes
([Storm-transposition recipes](../reference/sst-recipes.md)). `generate_sst_fixed_quota` runs the uniform,
enumerated-depth and parametric designs through the event loop of the reference storm-transposition driver
(`PointEstimate`, `FullUncertainty`, and `Predictive` with knowledge groups), writing `storm_index`,
`placement_index`, `multiplier`, `raw_weight` and `basin_average_depth`. `generate_sst_iid`,
`generate_sst_annual_maxima` and `generate_sst_parent_events` run the IID-event, annual-maximum and
parent-strata samplers on supplied uniforms. Each design admits only its own weight scopes, and a refusal
carries a stable code (`fixed-quota-as-iid`, `sst-mode`, `sst-slots`, ...).

### Knowledge uncertainty and `ku_group`

Knowledge (epistemic) uncertainty is an outer loop: each draw fixes the realization-scoped values (a frequency
curve row, an areal factor, the seasonality, the arrival rate, a catalog variant, a model's percentile or row
slot) and the events of that draw are sampled under them. `stochastics.knowledge.draw_knowledge` makes the
draws ([Knowledge uncertainty](../reference/knowledge.md)). The mode decides where the values live:

- `FullUncertainty`: realizations `0` to `R - 1`, one row of `realizations.parquet` per draw; every event of
  realization `r` uses row `r`.
- `Predictive`: one realization whose events carry the values of their own draw in the event rows, and a
  `ku_group` column naming the draw. Events of one group share every realization-scoped value. The
  post-processor groups by `ku_group`, never by a value, because two draws can share a value.

A recipe that breaks these rules is refused with the codes `ku-group`, `cadence` and `cadence-seam`.

The rainfall generator draws its knowledge values from an estimated uncertain or tabular frequency curve
(`curve_row` or the realization table), `areal_reduction_uncertainty` (an `ArealReductionSource`),
`seasonality_uncertainty` (a Wilson-score or Dirichlet `SeasonalitySource`) and the model's percentile and row
slots; in `Predictive` every event is its own knowledge draw (`ku_group` is the event index). The
storm-transposition generator draws catalog and arrival-rate knowledge uncertainty, and in `Predictive` lays out
`knowledge_groups` groups that share every stratum equally.

### Mode 1 volume frequency

The volume-frequency design (`volume-frequency`) is the flow analogue of Mode 2: an average-flow or volume
frequency curve is stratified the same way, `target` is the critical-duration mean flow (a volume divided by the
critical duration and the storage of one flow-hour), `areal_factor` is 1, and the pattern group (`pattern_id`,
`scale_factor`) selects and scales a hydrograph pattern (`kind` `hydrograph`, value unit `cfs` or `m3/s`,
`peak_value` the peak-window mean flow). Its recipes use the same magnitude and pattern column groups and the
`fixed-quota-event` scope, in all three modes. The generator (`stochastics.recipe.volume.generate_volume_frequency`)
and the hydrograph preparation are described in the guide [Volume-frequency recipes](volume-recipes.md).

### Secondary sources

A secondary source is a second, dependent input of the same event, such as a tributary inflow or a downstream
stage. Each secondary carries a token and travels in its own column family: `u2__<token>` (the copula-linked
uniform in (0, 1)), `target__<token>`, `pattern_id__<token>` and `scale_factor__<token>`; a secondary resampled
from a record instead references a chain through `chain__secondary:<token>`. The generators are described in the
guide [Secondary sources](secondary-sources.md).

### Resampled-record chains

The chain designs resample observed records with the date-index chain sampler
([Date-index chains](../reference/chains.md)). `chain-continuous` emits multi-year continuous meteorologic
sequences and `chain-inflow-events` emits inflow-record events; both declare the `nominal-year` scope (each
synthetic year weighs one over the number of years) and carry at least one `chain__<role>` column (`primary`,
`met` or `secondary:<token>`) naming a row of `chains.parquet`, which holds the chain's record indices. The
drivers are described in the guide [Nonparametric drivers](nonparametric-drivers.md).

### Named random streams

Every draw a recipe makes comes from a named stream of its one master seed, and every stream name is registered in
`stochastics.streams`, with the table it belongs to, its owner, its consumer and its layout. `resolve` returns the
registry row a concrete stream name matches, and refuses a name no row matches:

```python
from stochastics import streams

row = streams.resolve("IndependentEvents:YearCounts")
print(row.table, "|", row.owner, "|", row.consumer)
print(streams.is_knowledge_stream("IndependentEvents:YearCounts"))
```

See [Seeds and content identities](../reference/seeds-and-identities.md) for the seeding functions and the registry.

## 3. Any model

The model reads the recipe, applies each routed row, routes, and returns one value per event and recording
target. What it applies depends on the design:

| Design | What the model applies |
|---|---|
| rainfall and volume frequency | the pattern `pattern_id` scaled by `scale_factor` (`stochastics.apply.write_scaled`; `write_rainfall_event` materializes a rainfall row into the caller's unit buffers when Stochastics holds the prepared grids; for hydrographs `stochastics.apply.hydrograph.write_scaled_hydrograph` and `write_volume_event`) |
| storm transposition | storm `storm_index` at placement `placement_index`, multiplied by `multiplier` |
| chains | the record values at the chain's indices (`stochastics.chains.gather`, `RecordSeries.gather`) |
| model-held slots | the values of the `u__`, `seed__`, `pct__` and `row__` columns, through the model's own inversion |

Rows with a status other than 0 are not routed. Each model reaches the contracts its own way:

- **A model with its own replay adapter** checks the recipe's `model_configuration_hash` against the model
  before routing, and writes the responses with the SHA-256 of its release build as `model_identity`.
- **HEC-HMS, HEC-RAS and SWMM** apply the recipe through their input files: the scaled hyetographs or
  hydrographs of each event are written as model inputs, the model runs, and the harvested result (a peak flow,
  a stage) becomes the response. The recording target is `<element>/<variable>`. For a storm-transposition recipe, Stochastics writes
  the HEC-HMS inputs itself: the Grid Manager file, the mutated meteorologic model and control specification and
  `storms.csv` ([HEC-HMS grid, meteorologic, gage and storms files](../reference/exports-hms.md)), DSS
  precipitation ([DSS export](../reference/exports-dss.md)) and RainyDay NetCDF
  ([RainyDay export](../reference/exports-rainyday.md)). For a volume-frequency recipe or an inflow chain, it
  writes the event's inflow as a DSS flow series and the gage file a source element reads it through.
- **Academic models** call the apply kernels directly from Python, as the example below does.

The responses are one row per (event, target) keyed by the recipe's `event_index`, with the value, a status (0
routed, 1 not routed, 2 failed) and the recipe's fingerprint, which the join checks. `RoutedResponses.from_wide`
builds them from one column per target. Here the stand-in model computes curve-number excess in each
sub-basin and routes the total through a linear reservoir:

```python
def route(rainfall, area_sq_mi=(30.0, 10.0), retention=2.0, storage_hours=1.5):
    """A stand-in model: curve-number excess per sub-basin and a linear reservoir; returns the peak in cfs."""
    cumulative = np.cumsum(rainfall, axis=1)
    excess = np.where(cumulative > 0.2 * retention,
                      (cumulative - 0.2 * retention) ** 2 / (cumulative + 0.8 * retention), 0.0)
    inflow = 645.33 * (np.diff(excess, axis=1, prepend=0.0) * np.asarray(area_sq_mi)[:, None]).sum(axis=0)
    outflow, peak = 0.0, 0.0
    for q in inflow:
        outflow += (q - outflow) / storage_hours
        peak = max(peak, outflow)
    return peak


buffer = np.empty((2, grid.window_steps))
peaks = np.full(len(events["event_index"]), np.nan)
for row, status in enumerate(events["status"]):
    if status == 0:
        write_rainfall_event(recipe, int(events["event_index"][row]), patterns, buffer)
        peaks[row] = route(buffer)
responses = RoutedResponses.from_wide(
    ResponseMetadata(recipe.manifest.fingerprint, "example-reservoir", "example-1.0",
                     {"Outlet/Flow": {"units": "cfs", "harvest": "peak"}}, "workflow-guide", "1.0"),
    {"event_index": events["event_index"], "realization_id": events["realization_id"],
     "value__Outlet/Flow": peaks, "status": np.where(events["status"] == 0, 0, 1)},
)
```

`write_rainfall_event` refuses a skipped event (it is never routed as zero rain), a grid, unit table or pattern
table other than the recipe's, and a buffer of the wrong shape.

## 4. The post-processor

`EventTable.from_recipe` joins the recipe and the responses on `event_index` and assigns each cell its channel
(routed, missing, skipped mass, skipped draw, zero mass). The recipe's weight scope selects the measure
(`measures.from_weight_scope`: `fixed-quota-event` the stratified total-probability estimator
`StratifiedAnnual`, `iid-event` `PoissonEvents`, `annual-maximum`, `fixed-quota-annual` and `nominal-year`
`AnnualMaximum`), `assemble` reads the curves at the levels and AEPs asked for, and the results writer emits
the frequency-curve results 1.5:

```python
with tempfile.TemporaryDirectory() as folder:
    run = Path(folder)
    write_recipe(run / "recipe", recipe)
    write_responses(run / "responses.parquet", responses)
    table = EventTable.from_recipe(read_recipe(run / "recipe"), read_responses(run / "responses.parquet"))
    measure = measures.from_weight_scope(table.weight_scope)
    curves = assemble(table, measure, levels=[5000.0, 20000.0, 40000.0], aeps=[0.1, 0.01, 0.001])
    print(type(measure).__name__)
    print(curves.aep_at_level[0].round(5).tolist())
    print(curves.level_at_aep[0].round(1).tolist())
    print(curves.standard_error[0].round(5).tolist())
    parquet, csv = results.write_frequency_curves(run / "outlet", results.curves_table(curves),
                                                  results.metadata_for(curves, table))
    columns, metadata = results.read_frequency_curves(parquet)
    print(metadata["version"], metadata["uncertainty_method"], metadata["recipe_fingerprint"] == recipe.manifest.fingerprint)
```

```text
StratifiedAnnual
[0.91722, 0.16256, 0.01274]
[23257.8, 43428.3, 66827.5]
[0.0102, 0.01672, 0.00235]
1.5 none True
```

Reading the output: the annual exceedance probability of a 20,000 cfs peak is about 0.16 with a Monte Carlo
standard error of 0.017, and the 1 % AEP peak is about 43,400 cfs. A level below every routed response reads
an AEP of one, because the first stratification bin carries all the frequent mass; set `skip_event_aep` on the
stratification to leave frequent events unrouted as non-exceeding mass instead. The results carry the
`recipe_fingerprint`, so a curve names the decisions it came from.

Uncertainty products attach at this stage and are never combined in one artifact: Beta intervals at an
equivalent record length given as an input, the year-block bootstrap and the circular jackknife for
storm-transposition catalogs, and the realization ensemble of a `FullUncertainty` recipe. They are described in
[Frequency curves from routed responses](postprocess.md).

## 5. The same run with knowledge uncertainty

A `FullUncertainty` recipe holds `R` realizations, each with its own knowledge draw; here the seasonality is
uncertain (a Wilson-score source over observed month counts), so every realization draws its months from its
own monthly distribution. The model routes every realization's events exactly as before, and the
post-processor reads one curve per realization and summarizes them:

```python
from stochastics.knowledge import SeasonalitySource

full = generate_rainfall_frequency(
    curve=curve, magnitude=MagnitudeStratification(1e-4, 0.99, 10), grid=grid,
    patterns=patterns.summary, units=units, events_per_bin=10, master_seed=20261022,
    seasonality=[0, 0, 0, 1, 2, 3, 3, 2, 1, 0, 0, 0], mode="FullUncertainty", realizations=8,
    seasonality_uncertainty=SeasonalitySource("WilsonScore", month_counts=[0, 0, 0, 2, 4, 6, 6, 4, 2, 0, 0, 0]),
)
full_events = full.events()
full_peaks = np.full(len(full_events["event_index"]), np.nan)
for row, status in enumerate(full_events["status"]):
    if status == 0:
        write_rainfall_event(full, int(full_events["event_index"][row]), patterns, buffer)
        full_peaks[row] = route(buffer)
full_responses = RoutedResponses.from_wide(
    ResponseMetadata(full.manifest.fingerprint, "example-reservoir", "example-1.0",
                     {"Outlet/Flow": {"units": "cfs", "harvest": "peak"}}, "workflow-guide", "1.0"),
    {"event_index": full_events["event_index"], "realization_id": full_events["realization_id"],
     "value__Outlet/Flow": full_peaks, "status": np.where(full_events["status"] == 0, 0, 1)},
)
full_table = EventTable.from_recipe(full, full_responses)
ensemble = assemble(full_table, measures.from_weight_scope(full_table.weight_scope), levels=[20000.0], aeps=[0.01])
print(full.manifest.mode, ensemble.realization_count, len(full_events["event_index"]))
print(ensemble.aep_at_level[0].round(4).tolist(), ensemble.level_at_aep[0].round(0).tolist())
print(ensemble.summaries["p05"][0].round(0).tolist(), ensemble.summaries["p95"][0].round(0).tolist())
```

```text
FullUncertainty 8 800
[0.1461] [44625.0]
[44010.0] [45318.0]
```

Under full uncertainty the `aep-at-level` value is the realizations' mean AEP and the `level-at-aep` value is
the expected-probability level (the realizations' non-exceedance probabilities averaged at fixed levels, then
inverted); `summaries` holds the 5th to 95th percentile levels across realizations. Eight realizations are
far too few for a study; they keep the example fast.

## Limits

- The example is synthetic: the curve, the patterns and the model are invented, and the numbers do not describe
  a watershed.
- The rainfall generator takes sub-basin prepared depths and a zero antecedent offset in every mode; it does
  not emit secondary sources or chains (see the sections above for the designs that do).
- Neither a recipe nor the post-processor qualifies a model: the routed responses are only as good as the model
  that produced them.
