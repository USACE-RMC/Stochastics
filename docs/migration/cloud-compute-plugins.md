# The replaced cloud-compute plugins

Stochastics, run in a compute by the [stochastics plugin](https://github.com/USACE-Cloud-Compute/stochastics-plugin),
replaces five plugins of the FFRD cloud-compute chain and adds the frequency-curve aggregation of routed responses
that the chain lacked. This page maps what each plugin did to the package call that does it now. The plugin's own
migration guide maps every plugin attribute to an action attribute; the plugin actions named here are the entry
points of those calls.

The model runners that read these plugins' files (hms-runner, ras-runner, ressim-runner, consequences-runner) stay.
Stochastics writes their files from the recipe ([Files other FFRD plugins read](../reference/ffrd-files.md)), all on
one event numbering, so an event number means the same event in every file.

## Seed generator (seed-generator-plugin)

The seed generator wrote `blocks.json` (synthetic years and their events) and `seeds.json` (per-plugin seeds for
each event, block and realization). In Stochastics the recipe decides the years and their events at one master
seed; the two files are written from it for the plugins that still read them.

| seed-generator | Stochastics |
|---|---|
| blocks of events (`block-generation`, `block-generation-fixed-length`) | the generator's synthetic years and its occurrence model: `stochastics.recipe.sst.generate_sst_poisson_years`, `generate_sst_iid`, `generate_sst_annual_maxima`, `generate_sst_fixed_quota` |
| `blocks.json` | `stochastics.exports.ffrd.write_blocks_json` (`ffrd_blocks`, `blocks_json_text`) |
| `seeds.json` (`block-all-seed-generation`) | `stochastics.exports.ffrd.write_seeds_json` (`ffrd_seeds`, `seeds_json_text`); each plugin's seeds descend from the recipe's master seed on the stream `CloudCompute:{name}/Event`, `/Block` or `/Realization` (`seed_stream_name`) |
| `initial_event_seed`, `initial_block_seed`, `initial_realization_seed` | the recipe's `master_seed`; every stream's seed is `stochastics.random.derive_seed` of it |
| per-event and per-realization seed actions | none: every event's draws are in the recipe |

The seeds are derived, not the Go generator's values; a `blocks.json` slice of the generator's own test data
round-trips byte for byte.

## hms-mutator (hms-mutator-plugin)

hms-mutator drew storm centres from fishnets of candidate locations, wrote the storms table, and mutated each
event's HEC-HMS grid, meteorologic and control files. Stochastics computes each storm's exact valid placements on the
catalog grid, draws the events in the recipe, and writes the HEC-HMS files as model utilities.

| hms-mutator | Stochastics |
|---|---|
| fishnets of candidate centres (`valid_stratified_locations`) | the exact valid placements: `stochastics.geometry.placements.valid_placements`, prepared once in `stochastics.transposition.prepared` (no fishnet file) |
| `full_simulation_sst` (the events) | a storm-transposition recipe: `stochastics.recipe.sst` (the generators above) |
| `storms.csv` | `stochastics.exports.storms_csv.write_storms_csv` from `storms_rows_from_recipe` (contract `stochastics.hms.storms-table` 1.0), with its sidecar `crs_sidecar` |
| `single_stochastic_transposition` (`.grid`, `.met`, `Storm.dss`) | `stochastics.exports.hms_grid.storm_grid_records`, `write_event_grid`; `stochastics.exports.hms_met.rewrite_met`, `rewrite_control`; `stochastics.exports.dss.export_event` |
| `normalize`, `start_time_offset` | `stochastics.exports.hms_met.time_shift_minutes` (`TIME_SHIFT_METHODS`) |
| `select_random_basin` (a basin and control pair per event) | `stochastics.recipe.basin_files.add_basin_files` over a `BasinFileIndex` of the dated basin files |
| `calibration_event_names` (a calibration parameter set per event) | `stochastics.recipe.parameter_sets.add_parameter_sets` (stream `ParameterSet.Event`) |
| `sampling_method` `bootstrap` (`bootstrap_catalog`) | the year-block catalog bootstrap: `stochastics.catalog.bootstrap.StormCatalogSource` |
| `sampling_method` `jackknife` | none for the catalog; the post-processor's jackknife is experimental (`stochastics.postprocess.uncertainty.jackknife.circular_jackknife`) |
| storm-type seasonality | none: each event keeps its storm's month |
| kernel-scatter locations (`normal_density_locations` and related) | none: placements are exact |

## SLAM (slam-plugin)

The slam-plugin chained six actions from AORC to daily rainfall, water availability, annual maxima, L-moments and
the transposition domain. `stochastics.domain` is a port of SLAM-SIGSIM and the plugin's helpers (see
[Acknowledgements](../third-party.md)); one call runs every stage in memory.

| slam-plugin | Stochastics |
|---|---|
| `aorc_to_daily_nc`, `pp2wap`, `amc`, `lmc`, `clmpv` | `stochastics.domain.build_transposition_domains` (`TranspositionDomainRun`), or the stages one by one: `stochastics.domain.watershed_average_precipitation`, `annual_maxima`, `spatial_l_moments`, `similarity_domains`, `significance_domains` |
| `resample_km`, `resample_agg` | `stochastics.domain.coarsen` |
| `domain_mode` (`SIM`, `SIG`) | `DOMAIN_MODES` of `stochastics.domain` |
| `comp_method` | the `composite` argument of `build_transposition_domains` (`mean` or `median`) |
| the fixed bootstrap seed 42 | the stream `BOOTSTRAP_STREAM`; the `slam-compatible` compatibility mode (`COMPATIBILITY_MODES`) keeps the fixed seed |
| the domain shapefiles | `stochastics.domain.domain_geojson` (contract `TRANSPOSITION_DOMAIN_FORMAT`) |

The [SLAM domains guide](../guides/slam-domains.md) runs the pipeline; GROW is the package's other domain builder
([GROW domains](../guides/grow-domains.md)).

## storm-cloud (storm-cloud-plugin)

storm-cloud ran stormhub to scan the AORC archive, rank storms and publish a STAC storm catalog. Stochastics
reimplements stormhub's search, ranking and catalog semantics (no stormhub code is included) and reproduces the
ranking of the stormhub release storm-cloud pins.

| storm-cloud | Stochastics |
|---|---|
| the scan geometry and the 4-km sampling map | `stochastics gridded geometry`, `stochastics gridded sampling-map`; `stochastics.gridded.mirror.geometry.build_scan_geometry`, `stochastics.gridded.mirror.extract.build_sampling_map` |
| storm statistics and ranking (`top_n_events`, `min_precip_threshold`, `check_every_n_hours`) | `stochastics gridded stats`, `stochastics gridded rank`; `stochastics.gridded.mirror.stats.run_storm_stats`, `stochastics.gridded.mirror.ranking.run_storm_ranking` (profile `DEFAULT_RANKING_PROFILE`) |
| the storm catalog | `stochastics gridded catalog` (the catalog blob, contract `stochastics.forcing.catalog-blob`) |
| the STAC tree | `stochastics.exports.stac.write_storm_catalog` |
| `convert-to-dss` | `stochastics.exports.dss.export_storm` |
| `create-grid-file` (`catalog.grid`) | `stochastics.exports.hms_grid.write_grid_file` |

The [stormhub catalogs guide](../guides/stormhub-catalogs.md) and [forcing scans](../guides/forcing-scans.md) walk
through the commands.

## Fragility sampler (fragility-curve-plugin)

The fragility sampler drew a failure elevation for each structure in each event from its fragility curves. In
Stochastics the recipe draws one capacity per structure and year, and the failure elevations are read from it.

| fragility-curve-plugin | Stochastics |
|---|---|
| the curves model | `stochastics.fragility.read_plugin_curves` (also `read_response_function_xml`, `read_system_response`), giving `ResponseCurve` records |
| `all-samples`, `single-sample` | `stochastics.recipe.fragility.add_fragility` (one capacity per structure and year, recorded in the recipe) |
| `failure_elevations` (the table and one JSON per event) | `stochastics.apply.fragility.failure_elevations`, written by `stochastics.exports.ffrd.write_failure_elevations` |
| a structure that never fails in a year | the `no_failure` rule of `failure_elevations` (`NO_FAILURE_RULES`) |

The [fragility reference](../reference/fragility.md) documents the curve families and the draw.

## Frequency-curve aggregation

The chain had no plugin that turned routed responses into frequency curves. The post-processor does it for any
model's responses.

| Task | Stochastics |
|---|---|
| read the routed responses | `stochastics.responses` (contract `stochastics.responses` 1.0); `stochastics.responses.legacy` reads event logs of earlier formats |
| curves from responses and the recipe's weights | `stochastics.postprocess.assemble.assemble`, or `stochastics postprocess assemble` |
| missing or failed events | `assemble(missing_event_policy=)`, over the event table's binned rows (`stochastics.postprocess.table`) |
| intervals | the Beta limits at an equivalent record length (`stochastics.postprocess.uncertainty.beta.beta_limits_at_erl`), the bootstrap and the full-uncertainty bands |
| the curves file | `stochastics.postprocess.results.write_frequency_curves` (contract `stochastics.results.frequency-curves`) |

The [post-processing guide](../guides/postprocess.md) runs the whole chain on a fixture.
