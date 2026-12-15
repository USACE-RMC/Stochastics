# stochastics.results

`stochastics.results` writes and reads the frequency-curve results contract
`stochastics.results.frequency-curves` at revision 1.2
([contracts Section 12](../contracts.md#12-frequency-curve-results-stochasticsresultsfrequency-curves-12-and-13)):
the products of a model's stochastic run, converted from its results and event log.
Revision 1.3, written by the model-agnostic post-processor from a recipe and its routed responses, is
`stochastics.postprocess.results` ([post-processor reference](postprocess.md#results-15)); its reader reads
both revisions, and this module's reader reads the 1.2 columns of a 1.3 artifact.

| Function | Purpose |
|---|---|
| `curves_table(results)` | the curves table (Section 12.1) from a results dictionary: one row per (target, axis, node); full-uncertainty runs fill the `p05` to `p95` columns |
| `responses_table(log, catalog_fingerprint)` | the per-event responses (Section 12.2) from a storm-transposition event log, keyed by the Section 10 `event_id` |
| `manifest_from_event_log(log, ...)` | the Section 10 event manifest of the distinct logged events, repeated draws folded |
| `write_frequency_curves(stem, table, metadata)`, `write_responses(stem, table, metadata)` | write `<stem>.curves.parquet` or `<stem>.responses.parquet` and the CSV twin, atomically and byte for byte reproducibly |
| `read_frequency_curves(path)`, `read_responses(path)` | read an artifact back with its metadata |
| `file_sha256(path)` | the digest a companion artifact records (for example `manifest_sha256`) |

**Interpretation.** On `aep-at-level` rows `value` is the annual AEP at the level `x` and `standard_error` the
delta-method error (single-pass runs; NaN elsewhere); on `level-at-aep` rows `value` is the level at
the annual AEP `x`. Storm-transposition runs annualize the per-storm survival `p̂` as
`AEP(x) = 1 − exp(−λ p̂(x))`. Under full uncertainty, revision 1.2 writes the mean AEP on `aep-at-level` rows and
the mean of the realizations' levels on `level-at-aep` rows (a mean of quantiles); revision 1.3 writes the
expected-probability level there instead.

**Refusals.** The writers refuse an empty table, null cells, a table of the wrong layout, and metadata that lacks
a required key or holds a value that is not a single-line string or a number. The drivers that bind no storm
catalog write the sentinels `catalog_fingerprint = ""` and `lambda_basin = basin_hit_probability = nan`. The
readers refuse a file without metadata, another contract, a major version other than 1, or a missing 1.2 column.

**Verification.** `tests/test_results.py`: `test_curves_table_single_pass_layout_and_values`,
`test_curves_table_full_uncertainty_mean_and_percentiles`, `test_curves_table_reverses_ascending_aep_grids`,
`test_manifest_from_event_log_folds_duplicates_and_composes_aep`,
`test_manifest_from_event_log_round_trips_through_writer`, `test_write_frequency_curves_round_trip_and_determinism`,
`test_concurrent_writers_of_one_stem_both_complete`, `test_writers_reject_wrong_layouts`,
`test_metadata_validation_errors`, `test_every_design_carries_the_transposition_entries` and
`test_read_rejects_foreign_parquet`. The 1.3 reader's reading of 1.2 artifacts is
`tests/postprocess/test_postprocess_results.py::test_a_12_artifact_reads_with_the_13_columns_filled`.

::: stochastics.results
