# stochastics.gridded.assemble

## Forced storm dates

A forced date names a storm that a catalog must hold whether or not it ranks. It is either an exact
window start (`2015-12-07`, the 00 hour; `2015-12-07T06`; `2015-12-07T06:00:00`) or a window of
starts `<first>/<last>`, both ends included, in which the statistics row with the largest mean gives
the start, the earliest start on a tie. Only the rows of the storm statistics table are searched, so a
window searches the starts the statistics were computed for, and a forced storm is extracted from its
statistics row exactly as a ranked storm is.

| Mode | Selection | A forced date can be dropped | Arrival rate the blob declares |
|---|---|---|---|
| `enter` (default) | every forced storm, then ranked storms in por_rank order up to `--top`, skipping a ranked storm that starts fewer than `--duration` plus `--rank-buffer` hours (default 24) from a forced one, the span the ranking itself blocks | no | `statistical` (default): the exposure sum of the storms that count (below), as `user_specified`; `record-count`: every storm |
| `replace-candidates` | the statistics rows the forced dates admit, ranked as the `rank` command ranks (`--rank-threshold`, `--rank-buffer`), por_rank 1 through `--top` | yes, as with storm-cloud's `specific_dates` | record count |

The `replace-candidates` mode is the behaviour of storm-cloud-plugin's `specific_dates` (d754419,
`src/actions/process_storms.py`) and stormhub's `new_collection` (6819c65,
`stormhub/met/storm_catalog.py`), kept so that the two selections can be compared.

The blob format is unchanged: a catalog with forced dates is a `stochastics.forcing.catalog-blob`
1.2 blob whose provenance `selection` text names the forced dates, and beside it the record
`<name>.catalog-forced.json` (contract `stochastics.forcing.forced-storms` 1.0) lists each storm in
catalog order with its `forced`, `forced_date`, `would_have_ranked` and `statistical` flags and the
catalog's content fingerprint. A catalog built without forced dates has no record and is byte for byte
the catalog of the ranking alone.

A storm counts in rate and seasonality statistics unless it is forced and would not have ranked; a
forced storm would have ranked when its start is that of a storm of por_rank 1 through `--top`, or lies
fewer than the separation (`--duration` plus `--rank-buffer` hours) from one: the forced storm then displaces
that ranked storm, which the fill leaves out, and counts in its place. A storm
that is not forced came from the ranking and is always recorded as would have ranked, including a fill
storm past por_rank `--top` that entered because forced storms displaced ranked ones.
`statistical_storm_mask` and `statistical_arrival_rate` apply this rule for a catalog and its record.
`stochastics.gridded.storms.select_top_storms` takes the same forced dates for fixed-basin templates,
with the basin depth in place of the statistics-row mean.

::: stochastics.gridded.assemble
