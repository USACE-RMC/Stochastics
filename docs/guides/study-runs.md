# Study runs

`stochastics.study` runs a storm-transposition study's rainfall analyses from a study file to its page. A study file
names the basin's inputs and the recipe's choices; the runner executes the rainfall steps in order, each writing
tables, and the last step, `report`, reads the tables, grades the run and draws the Nonparametric SST Report. Every
step reads rainfall only and calls no runoff model. The page, its checks and its table contract are in the guide
[The Nonparametric SST Report](sst-report.md).

The study file's keys, the count laws, the catalog limits and the parents are on the reference page
[Study runs](../reference/study.md).

## A study

A study file is JSON. It holds the basin's facts for the report (`basin`), the basin polygon (`watershed`, a
GeoPackage, GeoJSON file or shapefile), the transposition domain (`domain`), optional sub-basins (`subbasins`, a folder
of `<name>.geojson` files or one polygon file whose `subbasin_field` labels each feature), a machine-local data folder
(`data_dir`, which may name an environment variable as `${NAME}`) for catalogs, grids and work files, and an output
folder (`out_dir`) for the report's tables and page. The `recipe` block holds the run's choices; `qaqc`, `checks` and
`erl_measure` override the QA/QC properties, the report's thresholds and the effective-record-length measure's draws.
The reference page lists every key.

`SstStudy.from_file` reads the file and refuses, when it loads, an unknown key, a value out of range, two settings that
cannot run together, an anchor list that cannot calibrate a rate, and an option the rainfall path cannot run yet.

Under `out_dir` the run writes `rainfall/` (the report's tables), `climatology/` and `run_receipt.json`; the
`report` step adds `basin_setup.json`, `run_inputs.json` and `report.html`. Under `data_dir` it keeps its work files and
`recipe-stamps/`, one stamp per finished step.

## The run order

`python -m stochastics.study.sst_run STUDY.json` runs the steps of `stochastics.study.sst_steps.STEPS` in
order:

| Step | Stage | Does |
|---|---|---|
| `catalog` | materializing | the storm catalog blob, read from the stormhub events folder when the study supplies no blob |
| `archive_geometry` | materializing | a built catalog's scan geometry of the watershed in the domain, after the inputs gate checks the domain contains the basin ([below](#building-the-catalog-from-the-archive)) |
| `archive_fetch` | materializing | every AORC chunk the windows read, after the inputs gate checks the disk has room; then that none is missing |
| `sampling_map` | materializing | the domain's 4-km sampling map, the grid the catalog is written on; a map the study supplies is only read |
| `archive_stats`, `archive_rank`, `archive_catalog` | materializing | `archive-top`: the stormhub-style statistics, ranking and top storms by overall rank |
| `domain` | materializing | a SLAM or grown transposition domain, built from `domain_source`; skipped for a user polygon |
| `geometry` | materializing | the basin, domain and sub-basin masks on the catalog grid |
| `aorc_stack` | materializing | the AORC annual maximum over the critical duration of every catalog cell |
| `normal_grid` | materializing | the normal grids (Atlas 14 and AORC), whose smoothing the sub-basin masks choose |
| `pot_record`, `pot_threshold`, `pot_catalog` | materializing | `pot-groups`: the hourly POT record, the threshold chosen stability first (threshold gate), and every storm group above it with its GPA ladder (catalog gate) |
| `totals` | validating | the storms' whole-block totals and hourly screen |
| `qaqc` | validating | quality control of the catalog and the sub-basin record, with an audit trail; a storm total far above its neighbours is corrected or stops the run ([below](#isolated-storm-totals)) |
| `record` | validating | the record's rainfall at every scale, with the QA/QC patch; skipped when the study supplies it |
| `measure` | running | the exact SST rainfall measure at every sub-basin and gage scale |
| `erl` | running | the effective record length, c and the overlap curve ([below](#the-effective-record-length)) |
| `tables` | running | the report's tables: exact curves and their diagnostics against the record |
| `atlas14` | running | the NOAA Atlas 14 curves averaged over each scale; skipped where the study has none |
| `gage_reference` | running | the regional GHCN-Daily rainfall-frequency curve of the domain's gauges times the record's ARF, at every scale; skipped where the study has none |
| `temperature_record` | running | the record's hourly 2-m air temperature at every sub-basin and at the basin, from the AORC temperature chunks of the masks' tiles alone ([below](#the-records-temperature)); skipped without temperature, with a supplied `met_record` or `record_series`, or when `meteorology` is skipped |
| `meteorology` | running | storm rain volume, temperature and Hamon PET against the record; skipped without temperature |
| `normalized_catalog` | writing_results | the catalog the study measured as a normalized blob, `<stem>.normalized.catalog` beside it, for programs that read storms from the blob ([below](#the-normalized-catalog)); skipped without `normalized_catalog` or when the recipe normalizes by no grid |
| `arf_nureg` | writing_results | the record's ARF against the NUREG/CR-7271 table (`arf_nureg.csv`), for information; it reads `arf.csv` alone, so a study without an Atlas 14 file has it too |
| `parametric` | writing_results | under `sampling.design parametric` (with `parent.kind catalog-pooled-gpd`), the parametric curves from the normalized catalog: `parametric_curves.csv` and `parametric.json` ([below](#the-parametric-curve)); skipped under every other design |
| `report` | writing_results | the Nonparametric SST page from the tables; after a gate stops the run, the early-exit page |

Each finished step stamps a digest of its input files, its settings and the steps before it. A step is current when
that digest is unchanged, so a second run reruns only what an edit touched and the steps after it. A setting enters a
digest only when it differs from its default. A skipped step removes the tables an earlier run of it wrote, so the
page never draws a stale copy. A run stopped by its cancel file (`--cancel-file`) resumes where it stopped, and the
receipt is written however the run ends.

<!-- snippet: skip reads a machine-local study folder -->
```python
from stochastics.study.sst_run import format_seconds, plan, run_study
from stochastics.study.sst_steps import STEPS
from stochastics.study.sst_study import SstStudy

study = SstStudy.from_file("my-basin/study.json")
for outcome in plan(study, STEPS):                 # what a run would do, changing nothing
    print(outcome.name, outcome.state, outcome.reason)

for outcome in run_study(study):                   # prints one progress line per count
    print(outcome.name, outcome.state, format_seconds(outcome.seconds))
```

The command line takes `--dry-run` (the plan), `--steps NAME ...` (run only those), `--force` (rerun the chosen
steps) and `--restamp` (carry current form-1 stamps into form 2, running nothing). A host passes its own
`emit=` to `run_study`; it receives the stage, the steps done of all the steps, and the
running step with its own count.

## Moving a study

A stamp holds each input by its file name, size and SHA-256, and every path among a step's settings by its file name
(stamp form 2, [Data contracts](../contracts.md) Section 56), so a study copied to
another folder or volume, a USB drive's coarser file times included, finds its steps current. Stamps written before
form 2 held each input's modified time and full paths. Restamp such a study where it stands, before the copy; a run
does the same on its way, rewriting each current form-1 stamp without rerunning the step. Then rewrite the study file's
absolute paths:

<!-- snippet: skip runs on a machine-local study folder -->
```
python -m stochastics.study.sst_run /mnt/old/hydrology/studies/basin.json --restamp
(copy /mnt/old/hydrology to /mnt/new/hydrology and verify the copy)
python -m stochastics.study.relocate /mnt/new/hydrology/studies/basin.json --from /mnt/old/hydrology --to /mnt/new/hydrology
python -m stochastics.study.sst_run /mnt/new/hydrology/studies/basin.json --dry-run
```

`relocate` rewrites every text value under the old root (at a folder boundary; a drive path without regard to case or
slash direction), writes the file with forward slashes and keeps the original as `<name>.json.bak`; relative paths need
nothing. Leave a GROW grid's `grid.json` as it is: the domain step reads it by content, and its barrier is compared by its
layer's digest, not its path. A form-1 stamp of a study copied without restamping no longer
matches, and its step reruns.

## Isolated storm totals

The hourly isolation rule looks only at hours of `qaqc.isolation_floor_in` (6 in) and more, so a spike that rains a few
inches an hour for days passes it: the South Platte catalog of the FFRD storm-transposition procedure (SOP v2, [From a finished study to a routed recipe](study-recipe.md)) held one cell of 87 in over 72 hours among
neighbours of 6 to 11 in. After the hourly repair the `qaqc` step therefore checks each storm's total field. A total
of `total_floor_in` (20 in) or more above `total_ratio` (2.5) times its 7 by 7 neighbours' median is listed; one at
`total_correct_ratio` (5) times or more, or beside a dry median, is acted on as `total_isolated` says:

- `correct` (the default): each of the cell's hours takes its neighbours' hourly median, as the hourly rule corrects a
  value; every cell-hour is in the patch the steps apply, and the cell in `qaqc_totals.csv` and on the page.
- `warn`: nothing is corrected, and the `catalog` gate fails at the `qaqc` step, naming each cell, its total and its
  neighbours' median, so the run stops before the measure.

Real orographic totals reach about four times their neighbours (Duwamish), so the default ratio leaves them alone; raise
`total_correct_ratio` past a total confirmed as real. A study with no such total keeps its outputs bit for bit.

```json
{"qaqc": {"total_isolated": "warn", "total_correct_ratio": 6.0}}
```

## Building the catalog from the archive

A study whose file holds a `catalog_build` block needs only its watershed and domain: the run builds the catalog itself.
Both methods start from the scan geometry, the AORC chunks and the 4-km sampling map; the catalog grid those lay is the
grid the masks, the record and the normal grids use before the catalog exists (`measure.catalog_grid`).

- `archive-top` mirrors a stormhub build: the statistics of every window start, the stormhub ranking, and the top
  `storms_per_year` times the record's years by overall rank (10 a year by default). A stormhub build's folder in
  `stormhub` is read only to report parity: how many of its top storms the catalog holds. With temperature
  co-transposed (`recipe.temperature.mode`), the step first fetches the temperature chunks the top storms read, then
  writes each storm's daily-mean temperature with it, `temperature_days` days from its storm date; the fetch must fit on
  the cache's volume at once, or the catalog gate fails before the catalog is built. Its gaps are filled by the
  `hour-day-cell` rule, as the POT build fills them, since a model binds only finite temperatures.
- `pot-groups` builds the POT recipe's catalog after the study's normal grids: the screened hourly record, the
  threshold and Poisson tables (`pot_score.threshold_tables`), a threshold chosen stability first
  (`pot_fit.stable_threshold`: the lowest line whose GPD shape and modified scale sit inside the 90 % bands of every
  higher line, with the blocked score test's p at least 0.05) or stated in inches, and every storm group whose deepest
  basin depth over the domain reaches it. Every pair deeper than the threshold belongs to a kept group, so the catalog
  is complete above it by construction, and the rate is counted. With temperature co-transposed, each storm's
  temperature is read with it, from the chunk cache and any `read_cache_dirs`, and filled by the `hour-day-cell` rule
  (`fill_daily_gaps`), since a model binds only finite temperatures.
  When the temperature chunks would not fit on the cache's volume at once, they are fetched a store year at a time
  into a staging folder under the study's work folder, each year's storms are extracted to a compressed staging
  file, and the year's chunks are dropped after its last storm; the blob is the same bit for bit.

```json
"catalog_build": {"method": "pot-groups", "threshold": "stable", "label": "POT storm groups"}
```

### Gates and early exits

A step may grade gates: checks of whether the run can go on, each `pass`, `warn`, `fail` or `not available`. A
`fail` stops the run before the work that depends on it; the steps after it keep their stamps and are reported
`not run (<gate> gate)`, and steps marked `after_stop` still run (the `report` step, which then draws an
early-exit page). The verdicts are kept in the step's stamp, so a current step gives them again, and every verdict is
written to `gates.json` in the output folder and to the receipt. A failed gate's step runs again on the next run, since
its cause may be fixed outside the study file; so does a step whose warning set `retry`, a warning that deferred the
step's work (the record's temperature when its fetch would not fit).

| Gate | Fails when | Warns when |
|---|---|---|
| inputs | more than 0.1 % of the basin lies outside the domain; a fetch would leave less than `min_free_gb` free; a chunk is still missing | the record's temperature fetch, one store year in flight, would leave less than the temperature floor free (the record is deferred, and the step retries next run) |
| threshold | no line is stable; the rate at the threshold is under 1.6 pairs a year (AEP 0.8 completeness) | over 10 % of sampled placements reject Poisson counts; the score test never reaches 0.10 |
| catalog | under 3 storms a record year; the GPA ladder holds above 1.6 pairs a year; the temperature fetch has no room (either method) | the ladder holds only to 1.6 to 3 pairs a year; under 95 % parity with a stormhub build |

Every step that runs also appends a row to `timings.csv` in the output folder: its wall time and the peak resident
memory of the process and its children while it ran (`peak_rss_gb`).

## The record's temperature

The `meteorology` step compares the SST's co-transposed temperature and Hamon PET with the record's: over every day
(`por_climate`), the 28 days after each deep record storm (`por_storms`) and the 28 days from each catalog storm's own
date (`same_dates`). A study that supplies `met_record` or `record_series` carries the record's temperature in it, and
wins. Any other study with
temperature on gets it from the `temperature_record` step, with no study-file key to set:

- **Support.** The rain record's masks and support: each sub-basin is the mask-weighted mean of its catalog cells, each
  read at the 1-km AORC cell nearest its centre, and the basin (`BA`) the same mean over its own watershed mask, never
  the sub-basins' mean. The meteorology tables read the basin from that column.
- **Hours.** From the hour ending 01:00 on 1 October before the first water year through the last hour of the last
  store year, in degrees Fahrenheit. A cell missing in an hour is left out of that hour's mean; an hour no cell of a
  mask holds is interpolated linearly between its neighbours.
- **Reading.** Only the `TMP_2maboveground` chunks of the tiles that hold the masks' cells. Chunks the study's cache
  lacks are fetched into a staging cache under the work folder a store year at a time and dropped once read; the
  study's own cache is never evicted. Before anything is fetched, the inputs gate's *temperature-record chunks* checks
  that the largest year in flight leaves `catalog_build.temperature_min_free_gb` (else `min_free_gb`) free, or 40 GB for
  a study that builds no catalog. When it would not, the record is deferred: a warning that retries, nothing fetched,
  an earlier record removed, and `meteorology` drawn without the record's side until a run has the room.
- **Cache.** `temperature-record/temperature_record.npz` under `data_dir`, with a `.json` beside it holding the
  fingerprint of the masks, the 1-km cells read, each store's metadata digest and the hours. A run whose fingerprint
  matches reads and fetches nothing.

## The normalized catalog

The study's steps read the catalog as the record found it and apply the QA/QC patch and the normal grid as they read
it, so the blob itself stays raw. A program that reads storms from the blob (the routing model, an HEC-HMS export, a
plugin fit on the catalog's kernels) needs the storms the study measured. Set `normalized_catalog` to a payload and the
`normalized_catalog` step, the last rainfall step, writes them beside the catalog:

```json
"normalized_catalog": "zstd-f32"
```

- **Blocks.** Each storm with its patched cell-hours written first, then divided by the recipe's normal grid at its
  cells (`normalize_blob`, applied by Stochastics, so HEC-HMS must not apply a bias grid as well).
- **Grid.** The normal grid becomes the blob's climatology adjustment, so the kernels read the isopercentile ratio at
  every placement.
- **Temperature.** A co-catalog's temperature is filled by the `hour-day-cell` rule when it is not already: a cell the
  archive never covers takes its nearest covered cell each day, since a model binds only finite temperatures.
- **Payload.** `zstd-f32` is lossless and smaller; `float32` is the uncompressed form. Both carry the same fingerprints.
- **Record.** `normalized_catalog.json` among the tables: the blob's folder, the grid, the payload, the patch's
  cell-hours and the normalization record binding the source's fingerprints to the written blob's.
- **Room.** The blob goes beside the catalog when that volume keeps 10 GB free after it. Otherwise it goes in the folder
  `normalized_catalog_overflow` names, when that volume does:

  ```json
  "normalized_catalog_overflow": "../overflow/catalog"
  ```

  With room on neither, the step writes nothing and the scorecard warns; the next run tries again. Like every
  path in the study file, a relative folder is read from the study file's folder, and environment variables expand.
- **Old co-catalogs.** A co-catalog built without the temperature fill may hold a cell missing on only some days, which
  only the hourly counts can fill. The step then writes nothing and warns to rebuild the co-catalog, and the page still
  draws.

Only `report` follows the step, so turning it on reruns the step and the page and nothing else. Dropping the key, or
normalizing by no grid, removes the blob the study's record names and the record, so no stale blob stays beside the
catalog.

## The effective record length

The `erl` step reads the pooled-exceedance dispersion ρ̄_eff of the catalog and writes `erl.csv` with two record lengths:
max(Y, Y / ρ̄_eff) at H = 0, which the intervals read by default (`uncertainty.erl_value`), and the form with the
heterogeneity penalty, Y (1 − ρ + H) / (ρ (1 − ρ) + H) at ρ = min(1, ρ̄_eff). It also writes `erl_terms.csv`, and
`overlap.csv` with the storm-rate interval's c and overlap curve κ(z); with a stated `uncertainty.erl` the step still writes
`overlap.csv` when the storm-rate interval reads it. The H = 0 record is graded with the storm-rate interval on AEP 0.95 to
0.05; the form with H and every other AEP are not. The measure is still labelled *provisional*. The
[technical reference](../technical-reference/effective-record-length.md) gives the formulation, what is graded and its
limits.

## The recipe

`SstRecipe` is the options schema of `stochastics` (`stochastics.recipe.options.SstOptions`). Its sections are `domain`, `critical_duration_hours`,
`normal_grid`, `arrivals`, `parent`, `storm_sampling`, `temperature`, `initial_conditions`, `sampling`, `catalog` and
`uncertainty`, every one optional. `recipe_record` writes a recipe's flat choices (the form study stamps use), with an
`options` entry for anything beyond them:

```python
from stochastics.study.sst import SstRecipe, rainfall_refusals, recipe_record

recipe = SstRecipe()
print(recipe_record(recipe))
print(recipe.storm_sampling, recipe.arrivals.rate, recipe.critical_duration_hours)

exposure = SstRecipe(storm_law="exposure")        # a flat key of earlier study files still reads
print(exposure.storm_sampling.law, rainfall_refusals(exposure))
```

The flat `storm_law` `exposure` reads as the `non-seasonal` storm-sampling law; the default is `seasonal`.

`rainfall_refusals` lists what the rainfall path does not run, each in a sentence that says what to choose instead:
the synthetic-year layouts `block` and `whole`, and `sampling.design` `parametric`, whose curves are the parent's
magnitudes on the catalog's patterns rather than the catalog the rainfall path measures (draw the parent beside the
curve with `parent.kind`, or read a parametric curve from the recipe `stochastics.recipe.parametric` generates).
`SstStudy` refuses such a recipe when it loads. The Monte Carlo, stratified and importance designs sample the law
the exact measure reads, so the rainfall path runs them as exact. Everything else
runs: a count law (`negative-binomial`, `binomial`, `empirical`, `water-year-coupled`) reads every curve as
AEP = 1 − G(1 − S(x)), a parent is drawn beside the nonparametric curve, and `bootstrap` or `jackknife` limits replace
the order-statistics band under every count law and both storm laws, each replicate refitting the law and the
seasonal weights on its own years unless `uncertainty.count_law` or `uncertainty.selection_weights` holds them (the
[reference](../reference/study.md#count-laws) gives the detail):

```python
import numpy as np
from stochastics.transposition.arrivals import NegativeBinomialArrivals

from stochastics.study.sst import SstRecipe, refused_options
from stochastics.study.sst_steps.links import AnnualLink

print(refused_options(SstRecipe.from_dict({"arrivals": {"process": "negative-binomial"}})))
print(sorted(refused_options(SstRecipe.from_dict({"arrivals": {"process": "binomial"}, "uncertainty": {"method": "bootstrap"}}))))

link = AnnualLink(NegativeBinomialArrivals(1.0, 2.0))   # a shape-2 law; the link takes the run's mean as an argument
print(link.aep(np.array([0.1, 0.01]), 4.0))             # 1 - (1 + 4 S / 2)^-2
print(link.anchor_rate(10.0, 0.05))                     # the mean count that puts S = 0.05 at AEP 1/10
```

## POT storm catalogs: what to keep

A POT storm catalog (`sst_steps.hour_pass`, `pot_score`, `pot_build`) keeps storms by depth, not by count. Three rules
decide how deep, and the POT Storm Catalog Report (`stochastics.study.report.pot_catalog`) shows them in its
Completeness part:

- **Selection line v.** The highest line such that storms with a mark below it supply at most 2 % of the worst
  sub-basin's annual maxima (`pot_series.choose_selection_line`, `SELECTION_SHARE`). The shares are routed shares
  where routed flows exist and rainfall shares otherwise, and the line names which it used.
  `pot_series.annual_maximum_shares` gives them exactly for Poisson years of any event set: routed peaks of a run's
  events, or sub-basin depths of a catalog's pairs. `pot_score` writes `selection.csv` on rainfall shares, each storm
  group marked by its deepest basin depth over the domain.
- **Seasonal weights over the mass above the matched depth.** The seasonal storm weight is normalized so the mass of
  pairs deeper than `storm_sampling.target_depth_in` is the exposure law's (`measure.weights_over_mass_above`). The
  tilt then moves the season of storms and not their rate above that depth: a fixed or counted rate takes each law's
  factor (`measure.fixed_rates`), and the seasonal law's rate above the depth equals the exposure law's exactly.
- **Completeness by depth.** The GPA ladder (`pot_ladder.gpa_ladder`, `gpa_ladder.csv`) reads a catalog's placed
  basin pairs a year at rungs from 0.5 to 12 pairs a year: at each, the exceedances' exact L-moments give a GPA, and its
  GEV through the rate at the threshold is read against the catalog's exact annual curve at T = 10 to 100 years. A rung
  holds when its shape is within 0.05 of the rarest rung's and its GEV within 5 %. The report's check passes when the
  ladder holds down to 3 pairs a year, warns from 1.6 to 3 and fails below 1.6, the AEP 0.8 completeness bound
  λS(u) = −ln 0.2.

```python
import numpy as np

from stochastics.study.sst_steps.pot_ladder import gpa_ladder, ladder_reach

edges = np.arange(12001) * 0.005
curve = 20.0 * (1.0 + 0.06 * edges / 0.8) ** (-1.0 / 0.06)   # a Poisson-GPA process, 20 pairs a year above 0 in
curve[-1] = 0.0
rows = gpa_ladder(curve, bin_in=0.005)
print([round(row["k"], 3) for row in rows], ladder_reach(rows))
```

## The parametric curve

A study can draw the parametric design's curve beside its nonparametric one. Set the design and the pooled parent in the
recipe, and name a normalized catalog, which the curve is drawn from:

```json
"normalized_catalog": "zstd-f32",
"recipe": {
  "sampling": {"design": "parametric", "scope": "poisson", "count": 10000},
  "parent": {"kind": "catalog-pooled-gpd", "threshold": 1.0}
}
```

The `parametric` step, after `normalized_catalog`, fits the pooled GPD of the catalog's (storm, placement) pairs above
the threshold at the rate those pairs exceed it, scales the patterns that reached the threshold to its magnitudes
(`stochastics.recipe.parametric.parametric_rainfall_curves`), and reads the curve on the basin and every sub-basin. It
writes `parametric_curves.csv` and `parametric.json` (contracts Section 58), and the page draws a **Parametric curve**
section. The parent is fitted once, by this step: the `parent` step writes no `parent.csv` under the parametric design. Every
check still reads the nonparametric curve.

- Only `catalog-pooled-gpd` runs with the parametric design. `catalog-poisson-gpd` counts storms above the threshold a
  year, not the pairs, so it is refused; a user or regional parent is refused by the study, which names the pooled one.
- `sampling.scope poisson` draws `sampling.count` Poisson years; the annual scope draws `count / bins` years in each of
  `sampling.bins` parent strata (20 by default). `sampling.seed` seeds both.
- `sampling.pattern_pairing` (kNN by default) and `sampling.pattern_neighbours` (50 by default) choose each magnitude's
  pattern.
- The study needs `normalized_catalog` and a normal grid other than `none`, so the curve reads the storms with the QA/QC
  patch, and every storm must cover the critical duration.
- While the normalized catalog is not written (its step deferred for room), the step warns and retries on the next run.
