# Files other FFRD plugins read

Stochastics replaces six cloud-compute plugins (the seed generator, hms-mutator, SLAM, storm-cloud, the fragility
sampler and the frequency-curve aggregator), but not the plugins that read their files: hms-runner, ras-runner,
ressim-runner and consequences-runner. This page lists the files Stochastics writes for those readers, and which
public functions write them. The layouts are specified in contracts Sections 46 to 48. The HEC-HMS text files
(`storms.csv`, `.grid`, `.met`, `.control`) are on
[HEC-HMS grid, meteorologic, gage and storms files](exports-hms.md).

## One event numbering

hms-runner names its outputs by the storms-table event number. consequences-runner walks the block ranges, and the
other runners read `event-data/<n>`. So every file of one run must give an event the same number.
`stochastics.exports.ffrd.ffrd_event_numbers` provides two numberings:

- **`exported`**: the routed events of every realization, numbered 1, 2, ... in event order.
- **`event-index`**: `event_index + 1`, the numbering `storms.csv` used before. It still uses it by default, so
  existing callers are unchanged.

Every FFRD writer takes `numbering` as a required argument. Pass the same value to `storms_rows_from_recipe`
and `crs_sidecar` so that `storms.csv` agrees with the files below.

## Blocks and seeds

| File | Writer | Reader |
|---|---|---|
| `blocks.json` | `write_blocks_json(recipe, path)` | consequences-runner |
| `seeds.json` | `write_seeds_json(recipe, plugins, path, master_seed=...)` | none of the kept plugins at the surveyed commits |

A block is one synthetic year of one realization, so the recipe must be laid over synthetic years. An empty year is
an empty block. Each plugin's seeds come from the recipe's one master seed, through the streams
`CloudCompute:<plugin>/Event`, `/Block` and `/Realization`. An event carries its own event seed plus the seeds of its
block and its realization, at the same cadence as the replaced seed generator. The values are not the Go
generator's.

The writer reproduces the seed generator's own `blocks.json` test data byte for byte:

```python
from stochastics.exports.ffrd import blocks_json_text, go_json_float_text, read_blocks_json

text = ('[{"realization_index":1,"block_index":1,"block_event_count":2,"block_event_start":1,"block_event_end":2},'
        '{"realization_index":1,"block_index":2,"block_event_count":0,"block_event_start":3,"block_event_end":2}]')
blocks = read_blocks_json(text)
assert blocks_json_text(blocks) == text
assert blocks[1].block_event_count == 0
assert go_json_float_text(100.0) == "100" and go_json_float_text(1e-7) == "1e-7"
```

## Failure elevations

`stochastics.apply.fragility.failure_elevations(recipe, locations)` reads every routed event's breach trigger at
each named location from `trigger_elevations`. All events in one synthetic year share it.

In a year where a structure cannot fail, the trigger is infinite. A runner cannot read that, so one of three things
is written instead:
- the structure's highest curve load (the default);
- a value the caller gives;
- nothing: the export is refused.

`stochastics.exports.ffrd.write_failure_elevations(directory, recipe, table)` writes three files, in the fragility
plugin's layout:
- `system-response/failure_elevations.csv`;
- one `event-data/<n>/system-response/failure_elevations.json` per event;
- a sidecar, `failure_elevations.no-failure.json`, naming the events that hold the no-failure value.

ras-runner matches each `location` to the HEC-RAS structure's connection name exactly.

## HEC-HMS basin files

A basin file is a base basin model (a parameter set: transform and loss parameters) hot-started at one date from
a period-of-record run, whose states every parameter set shares at that date. The index keys each file by date and base:

1. `stochastics.recipe.basin_files.read_basin_index(directory)` reads basin-record-gen's
   `data/basinmodels/<YYYY-MM-DD>_<base>.basin` files, with one `data/controlspecs/<YYYY-MM-DD>.control` per date.
   It also reads the Duwamish model's numbered pairs (434 storms × 6 calibrated base models).
2. `add_initial_conditions` draws each event's starting-state date, over a date-only state record of
   `BasinFileIndex.dates`.
3. `stochastics.recipe.parameter_sets.add_parameter_sets(recipe, labels)` draws each event's **parameter set**:
   one member of the watershed's small ensemble of calibrated transform and loss parameters, uniformly per event
   from the stream `ParameterSet.Event`, as hms-mutator drew a calibration event. It records the result in the
   recipe itself (column `parameter_set`, input `parameter_set_labels`), so HEC-HMS and any other model
   apply the same set to the same event.
4. `add_basin_files(recipe, index)` records each event's file in the event column `basin_file`, and the
   index hash in the input `basin_index_sha256`.
   - The file is the one of the event's `resampled_date`. For pairs built per storm it is the one of the storm's own
     date instead (`date_source="storm-date"`). A `day_tolerance` (default 0) lets a storm take the nearest
     pair within that many days, and the recipe records each use.
   - The base is the label of the event's parameter set, a named base, or the index's only base.
5. `basin_paths(recipe, index)` gives the storms table's `basin_path` column.

## HEC-HMS storms

- **Storm names hold no `st`.** hms-runner upper-cases it in its DSS copy and grid filter, but not in the met.
  - `stochastics.exports.dss.event_storm_name` gives `e<NNNNNN>_<YYYYMMDD>`: one storm per event, for v2, whose
    temperature belongs to the event alone (`export_event` writes its DSS file), and for any catalog Stochastics
    normalized, whose placements are each scaled for their own move.
  - `catalog_storm_name` gives `c<NNNNN>_<YYYYMMDD>`: one storm and one runner invocation for all of a catalog
    storm's events. It is valid only when every placement uses the same grids: a catalog that is not normalized,
    or raw storms with HEC-HMS's bias grid.
- **Grid records.** `stochastics.exports.hms_grid.storm_grid_records` gives each storm a precipitation grid and a
  temperature grid under its name, both naming the DSS copy hms-runner makes.
- **Storm-centre unit.** It has no default: pass `"us-survey-foot"` for storm-cloud catalogs, or `"metre"` for a
  model whose storm centres are SHG coordinates, such as Duwamish.
- **Bias grid.** This applies on the `hec_hms` normalization route only.
  - `stochastics.exports.hms_grid.bias_grid_record` writes the block: a `Precipitation-Normal` grid read from a
    GeoTIFF the caller stages.
  - `rewrite_met(..., bias_grid_name=, meteorology_name=)` names the grid and keeps the met's own name.
  - A live run confirmed that HEC-HMS then scales each moved cell by `bias(destination) / bias(source)`.
  - A catalog normalized by Stochastics is already scaled, so HEC-HMS must get no bias grid.

## Mode 2 through HEC-HMS

A Mode 2 event runs on gages:
- `stochastics.exports.hms_met.rewrite_subbasin_gages` points each sub-basin of a Specified-Hyetograph meteorologic
  model (which HEC-HMS writes as `Specified Average`) at the event's gage.
- `write_specified_hyetograph_met` writes such a model from scratch.
- `mode2_control_window` gives the control window: exactly the window the gage series covers.

## API

::: stochastics.exports.ffrd

::: stochastics.recipe.basin_files

::: stochastics.recipe.parameter_sets
