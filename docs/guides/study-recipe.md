# From a finished study to a routed recipe

A storm-transposition study (the [study runner](study-runs.md)) ends with its products on disk: the resolved recipe and
its rate, the normalized catalog, the seasonal storm weights, the lapse rate and elevation grid, and the basin geometry.
`stochastics.recipe.study.compose_study_recipe` turns those products into the event recipe a basin model routes, so a
runner or a cloud-compute plugin makes no sampling decision of its own. One call composes one arm of the storm-transposition
standard operating procedure (SOP) of FEMA's Future of Flood Risk Data (FFRD) program: v1, storms drawn by their
exposure; v2, storms drawn by the seasonal storm law; or v2+, the parametric study (below). Each arm comes in one of
two layouts over the same law:

- **naive**: plain Monte Carlo, the uniform design's events laid over Poisson synthetic years;
- **importance**: the [site mixture](site-mixture.md), events drawn to spend effort on every sub-basin's tail and
  weighted by their likelihood ratios, with a routing view the holder runs.

The importance curve is compared only against its own naive curve: both layouts sample the one catalog, rate and storm
law. The layouts' estimators are in [Annual curves from water-year cells](water-year-cells.md) and
[Importance sampling a study, end to end](importance-sampling.md); the file layout is
[contracts Section 50](../contracts.md#50-study-bundle-input-layout) and the recipe's record
[Section 51](../contracts.md#51-composed-study-recipe-stochasticsrecipestudy-recipe-10).

<!-- snippet: setup
import sys
import tempfile
from pathlib import Path

import stochastics

sys.path.insert(0, str(Path(stochastics.__file__).resolve().parents[2] / "tests"))
from recipe.study_bundle_cases import GRID_DECLARATION, state_record, write_bundle

scratch = Path(tempfile.mkdtemp())
v2_folder = write_bundle(scratch, arm="sop-v2")
v1_folder = write_bundle(scratch, arm="sop-v1")
plus_folder = write_bundle(scratch, arm="sop-v2plus")
routing_grid = GRID_DECLARATION
record = state_record()
-->

## The bundle

The bundle is the study arm's folder. `read_study_bundle` finds its tables (`out/rainfall`, `tables` or the folder
itself), loads each product and checks them against each other: the blob is the one `normalized_catalog.json` records,
the weights list every catalog storm in order, the exact lapse rate is the one estimate that agrees with the study's `met_lapse_rate.csv` (a study keeps one per rerun), the elevation lies on the catalog grid.

```python
from stochastics.recipe.study import read_study_bundle

v2 = read_study_bundle(v2_folder)
print(v2.arm, v2.arrival_rate, v2.options.storm_sampling.law, v2.lapse_rate.method)
print(sorted(v2.files))
```

| File | Arm | Read as |
|---|---|---|
| `<tables>/recipe.json` | both | the study's choices (`SstOptions.from_record`) and its rate |
| `<tables>/normalized_catalog.json` and `catalog/<name>` | both | the normalized blob, mapped, and its temperature |
| `<tables>/storm_weights_<grid>.csv` | v2 | the seasonal weight of each storm |
| `<tables>/met_lapse_rate.csv`, `elevation/elevation-<hash>.npz`, `elevation/lapse-<hash>.json` | v2 with a lapse rate | the monthly lapse rate and the terrain |
| `normal-grid/<normal_grid>.npz` | both | the grid the catalog was divided by, checked against the normalization record |
| `geometry.npz` | both | the watershed, the placement region and the sub-basins |

A study whose `normalized_catalog` step has not run has no normalized blob, and the reader says so. The bundle also
carries the normalization record (`v2.normalization`) and the grid the catalog was divided by (`v2.normal_grid`), so an
exporter gives a model that applies the ratio itself the right grid (`stochastics.normalization.isopercentile.hms_bias_grid`). Load the bundle once
and compose both layouts from it: each call rebuilds the kernels, never the catalog.

## Composing each layout

The routing model declares its grid (`GridDeclaration`: step, window, storm offset, unit system); the pair tables read the
study's own critical duration. One master seed drives every stream.

```python
from stochastics.recipe.study import compose_study_recipe

naive = compose_study_recipe(v2, layout="naive", grid=routing_grid, master_seed=20261125, years=200,
                             state_record=record)
importance = compose_study_recipe(v2, layout="importance", grid=routing_grid, master_seed=20261125, events=650,
                                  state_record=record)
print(naive.recipe.manifest.counts.synthetic_years, naive.recipe.events().rows)
print(importance.recipe.manifest.design, importance.routed.manifest.design)
print(importance.record["design"]["mixture"]["max_weight"])
```

`naive.recipe` is routed as it is. `importance.recipe` carries the importance weights the post-processor reads, and
`importance.routed` is the same events under the uniform design's weights, which the holder routes. Write both with
`stochastics.recipe.parquet.write_recipe`; the same seed writes the same bytes.

The naive layout counts `years` (its events are `round(rate * years)`) or, in their place, `events` (its years are then
`max(1, round(events / rate))`, which is `years` itself when the rate exceeds one storm a year). The importance layout
counts `events`, by default the naive layout's count at 2,000 years.

## What each arm does

The arm is the study's: SOP v2 under the seasonal storm law, SOP v1 otherwise, and `arm=` only checks it.

- **Catalog.** Under v2 the storm weights first (`with_selection_weights`), then the study's rate
  (`with_arrival_rate`: v1's fixed rate, v2's counted rate), then the temperature blocks attached.
- **Temperature.** Declared on both arms when the blob carries temperature, so every storm reaches the model with its
  own (`with_temperature`); under v2 adjusted for elevation by the study's lapse rate, under v1 never.
- **Starting states.** With a state record, as the study's `initial_conditions` say: one record water year per
  synthetic year, the importance layout then laid over the record's water-year cells and each cell reading its own
  year; or one draw per event.

```python
v1 = read_study_bundle(v1_folder)
first = compose_study_recipe(v1, layout="naive", grid=routing_grid, master_seed=7, years=50)
temperature = first.recipe.manifest.configuration["temperature"]
print(first.record["arm"], first.record["arrival_rate"], "elevation_adjustment" in temperature)
```

## The SOP v2+ arm: a parametric study

A study under `sampling.design: parametric` draws the pooled-GPD parent's magnitudes on the catalog's own patterns
([its parametric step](study-runs.md), contracts
[Section 58](../contracts.md#58-study-parametric-curves-parametric_curvescsv-parametricjson)). Its bundle holds
`parametric.json`, and its arm is `sop-v2plus`. The composer restores the step's fit instead of refitting it:

- It checks that the record was fitted on this bundle and this study file: the catalog, its rate, the
  critical-duration pair table, the parent's fit, kind, rate and threshold, and the study's sampling scope, count,
  seed and pattern pairing. A record that differs in any of them is refused, naming each.
- It restores the design and the parent's rate, then draws with the generator the step used. That is Poisson years
  (give `years`; the study's own count by default), or annual strata (give `events`).
- The temperature and starting states are then the other arms' steps. The temperature is lapse-adjusted where the
  bundle holds a lapse rate, whatever the storm law, as under SOP v2. Annual strata hold no synthetic years, so they
  draw starting states per event.

At the step's own grid, count and seed the events are the step's recipe bit for bit. At the routing model's grid they
are the same draw, laid on that grid.

```python
plus = read_study_bundle(plus_folder)
parametric = compose_study_recipe(plus, layout="naive", grid=routing_grid, master_seed=20261126, years=20)
print(parametric.record["arm"], parametric.recipe.manifest.design, parametric.record["parametric"]["generator"])
```

The arm composes the naive layout only; its importance layout is refused.

## HEC-HMS starting states

A HEC-HMS model hot-started from a period-of-record run holds one basin file per date. The package draws the date;
the exporter holds the files. `basin_state_record` makes the files' dates a state record, and the composer gives each
event its `resampled_date` alone, in its storm's calendar month, one record water year per synthetic year where the
dates cover complete water years (the study's `initial_conditions`). It writes no state column: after composing, the
caller adds each event's basin file for its date and base model (`stochastics.recipe.basin_files.add_basin_files`, the record built from `BasinFileIndex.dates`) and any parameter sets (`stochastics.recipe.parameter_sets.add_parameter_sets`). Without a state record no date is drawn, and each event starts from
its storm's own date.

```python
from datetime import date, timedelta

from stochastics.recipe.initial_conditions import basin_state_record

days = [date(1984, 10, 1) + timedelta(days=d) for d in range(12 * 365 + 3)]  # a daily period-of-record run
hms = compose_study_recipe(v2, layout="naive", grid=routing_grid, master_seed=11, years=40,
                           state_record=basin_state_record(days))
events = hms.recipe.events()
print(hms.record["starting_states"], events["resampled_date"][:5])
```

Scattered dates (one per storm, say) hold no complete water year, so the per-year draw is refused on them; ask for a draw
per event with `state_settings={"per_year": False}`; where the dates leave a storm's calendar month empty, widen the
window, for example `state_settings={"per_year": False, "mode": "date", "half_width": 45}`.

## Reproducing a design

The importance record holds the design's document. Passing it back as `importance_design` rebuilds the same mixture
(`SiteMixtureDesign.from_dict` refuses another table or a mixture that does not reproduce its fingerprint), so a later
run draws the same events:

```python
again = compose_study_recipe(v2, layout="importance", grid=routing_grid, master_seed=20261125, events=650,
                             state_record=record, importance_design=importance.record["design"])
print(again.recipe.manifest.to_json_bytes() == importance.recipe.manifest.to_json_bytes())
```

The sub-basin axes are computed one sub-basin at a time (`subbasin_axes`); a run that already holds them passes
`importance_axes`.

## The record

Both recipes carry `configuration.study_recipe`: the arm, the layout, the rate and how it was set, the storm law, the
years and events, the design, the temperature, the starting-state draw, the master seed, the normal grid's name and
fingerprint, and the SHA-256 of every bundle file read (the blob by its content fingerprint). A receipt names its inputs from it.
