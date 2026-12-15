# Fast basin ARF and historical storm templates

Use a fixed-basin scan when you need the rainfall that actually fell over a basin. It reads only AORC precipitation tiles intersecting positive basin support, reduces hourly fields immediately, and saves yearly checkpoints. It does not build a storm catalog, enumerate transpositions, run FFTs, or reproject rainfall to SHG.

<!-- snippet: skip reads the AORC archive over the network -->
```python
from stochastics.gridded import (
    prepare_basin, plan_basin_scan, scan_basin,
    select_top_storms, extract_storm_templates, write_storm_templates,
)
from stochastics.gridded.cache import ChunkCache
from stochastics.frequency.arf import assess_arf

cache = ChunkCache("aorc-cache")
basin = prepare_basin(
    "watershed.geojson", cache=cache,
    subbasins={"Upper": "upper.geojson", "Lower": "lower.geojson"},
)
plan = plan_basin_scan(
    basin, first_start="1979-02-01T00", last_start="2024-12-31T23",
    durations_h=(24, 48, 72), cache=cache,
)
scan = scan_basin(plan, cache=cache, memory_budget_mb=768)
assessment = assess_arf(scan, return_periods_years=(2, 5, 10, 20))
selected = select_top_storms(scan, duration_h=72, count=5)
templates = extract_storm_templates(selected, cache=cache)
write_storm_templates(templates, "basin-top-five")
```

`prepare_basin` refuses sub-basins that do not partition the watershed exactly. Polygons digitized
independently usually overlap and leave slivers along shared edges; reconcile them first, in an
equal-area projection, and write the files `prepare_basin` reads:

<!-- snippet: skip needs a study's sub-basin polygons -->
```python
from stochastics.gridded.basin_partition import reconcile_partition, write_partition_geojson

result = reconcile_partition(polygons_epsg5070)        # {name: shapely polygon}
written = write_partition_geojson(result, "gis", transform=to_lonlat.transform)
basin = prepare_basin(written["watershed"], subbasins=written["subbasins"], cache=cache)
```

Each overlap stays with the smaller covering sub-basin; each interior gap goes to the neighbour
sharing the longest boundary with it. `partition.json` records every moved face and the area table,
and the call refuses to move more than `max_moved_fraction` (0.1 % by default) of the watershed.

The Python API reads cached inputs only. First probe stores and fetch `plan.chunk_keys` using `StoreFetcher`, or use the CLI acquisition gate below. For a storm-only scan set `durations_h=(72,)` and `include_cell_maxima=False`. Changing the return periods, storm count, or separation uses the saved summaries without rescanning the archive. `read_basin_scan(scan.work_dir)` opens those summaries without the source cache.

`estimate_areal_reduction` is the descriptive alias of `assess_arf`.

## What the ARF means

For each duration and return period, the assessment divides the basin annual-maximum quantile by the area-weighted mean of the individual cell annual-maximum quantiles. Cell maxima can occur in different storms. All quantiles use the same complete calendar years, assigned by window start. At least ten complete years are required. Weibull plotting positions are interpolated linearly in probability, with no tail fit, extrapolation, or endpoint clamping. With n complete years, the largest supported return period is n+1 years. Each row includes n/T expected exceedances and an explicit status.

This is an empirical **grid-cell-to-basin** assessment. AORC grid cells are spatial estimates and do not independently validate a gauge-to-basin factor for NOAA point frequency curves. Ratios above one and zero denominators remain visible. Review `assessment.rows`, `included_years`, `excluded_years`, `exclusion_reasons`, and scan quality before use.

Physical weights multiply exact index-grid polygon overlap fractions by full-cell WGS84 ellipsoidal areas. That approximates the true geographic intersection area in boundary cells. `weighting="area-fraction"` explicitly reproduces the SST weighting policy. Subbasin masks must partition the basin; gaps or overlaps are rejected.

The bundled Trinity above Dallas polygons currently fail this strict partition check: their 43 subbasins differ from the watershed by 0.073 km² of absolute overlap/gap area (0.000466% of basin area). Basin-wide assessment and ranking work with the watershed boundary. Spatial export to the 43-subbasin model requires reconciliation of the source GIS first. The Trinity example defaults to one named aggregate subbasin; it does not bind that aggregate to the 43-subbasin model.

A routing model that takes a scalar or duration-only ARF reads one return-period slice, selected explicitly:
`to_areal_reduction_factor` returns the package's `ArealReductionFactor` (`stochastics.frequency.arf_table`), a
fixed factor or a duration curve with its extrapolation sides, which the model's adapter converts to its own
class. `templates.to_pattern_templates()` returns the portable `PatternTemplates` (contract
`stochastics.transposition.pattern-templates` 1.0, [Data contracts](../contracts.md) Section 24), which
`PatternTemplates.write` stores and `PatternTemplates.read` restores without the archive; the model's adapter
checks its sub-basin names and areas against the templates and converts millimetres to its units.

That slice is held fixed; it does not vary with each sampled event's frequency. Unavailable or nonpositive slices are refused.

## Templates and model binding

Ranking is a global descending greedy selection of complete positive 72-hour basin sums, with earliest starts breaking exact ties. The default 72-hour minimum start separation prevents overlapping windows; it does not establish meteorological independence. A larger separation is available. Fewer than five eligible events returns fewer templates and a reason.

Templates retain original incremental hourly basin and named-subbasin rainfall in mm. Defaults contain exactly 72 hours; optional before/after padding is explicit and must also be complete. AORC end stamps shift one hour to interval-start stamps during binding. Entry names retain original dates; entries have equal sampling weights and all-month eligibility. Source dates do not silently restrict the engine's independently sampled seasonality.

Binding verifies exact subbasin names and checks each model drainage area against the physical geometry area (1% relative tolerance by default, caller configurable). Model units select mm or inches. Rainfall is not rescaled to hide area differences. A model scales frequency events in its own runs. With the event recipe (`stochastics.recipe`) this package makes the sampling decisions (pattern selection and the scale factor) from a summary of the patterns, and the scale is applied by whoever holds the patterns: the engine for its own pattern set, or this package when it holds the templates. Original geometry area and the selected weighting convention are retained with the templates.

## Command line

```text
stochastics gridded basin-scan --watershed watershed.geojson --subbasins-dir subbasins --first-start 1979-02-01T00 --last-start 2024-12-31T23 --cache-dir aorc-cache --budget-only
stochastics gridded basin-scan --watershed watershed.geojson --subbasins-dir subbasins --first-start 1979-02-01T00 --last-start 2024-12-31T23 --cache-dir aorc-cache --fetch --yes
stochastics gridded arf --scan WORK_DIRECTORY --return-periods 2 5 10 20 --out basin-arf
stochastics gridded top-storms --scan WORK_DIRECTORY --count 5 --out top-five
stochastics gridded top-storms --scan WORK_DIRECTORY --extract --cache-dir aorc-cache --out templates
```

Without acquisition flags, `basin-scan` uses cached metadata/chunks only. Acquisition modes may probe metadata to determine the budget; precipitation is fetched only with `--yes`. `--budget-only` stops after reporting the budget. Keep cold network acquisition time separate from cached scan timing.

ARF, selection, diagnostics and templates use versioned JSON/NPZ pairs. JSON is the completion marker, with hashes for metadata and arrays. A damaged or changed source checkpoint is refused. Source refreshes should use a new work root after deliberate review; changing return periods does not require a new scan.

## Catalog diagnostics

Existing mean/max statistics give a fast **event concentration ratio**, not a frequency ARF. `catalog_table_diagnostics` requires caller-verified matching basin identities and preserves native recorded weighting, rounding and best-placement semantics. Legacy tables do not establish complete hourly coverage or fixed-home ranking.

`catalog_storm_diagnostics` accepts a loaded storm catalog or a blob path, an explicit matching `stochastics.geometry.Grid`, area weights on that grid, a basin fingerprint and native depth units. It reports peak-basin-window depth divided by the largest cell accumulation in that same window. It uses geographic home sampling by default or explicit integer offsets. Storm source-row/column fields are informational and do not silently move the basin. Footprint, duration and timestep limitations produce statuses. Catalog blocks lack per-hour observation masks, so completeness is labeled unknown.

Blob diagnostics read one storm at a time and verify the entire content fingerprint. Known invalid cells in the optional data-valid grid prevent a ratio and that grid is separately fingerprinted. This bounds memory but still reads a large blob in full. Source-ranked catalog top-five entries are not necessarily the five largest historical basin storms.

```text
stochastics gridded catalog-diagnostics --table storm-stats.csv --basin-fingerprint ID --expected-basin-fingerprint ID --out catalog-ratios
stochastics gridded catalog-diagnostics --blob storms.catalog --mask weights.npy --grid catalog-grid.json --basin-fingerprint ID --depth-unit in --out home-ratios
```

The mask must already be in the catalog CRS; the command does not infer a transform. The grid JSON holds `origin_x`, `origin_y`, `cell_width`, `cell_height`, `rows`, `columns`, and `crs_token`.

## Hourly series for chains

`extract_basin_series` reads the same tiles once more, with AORC 2-m temperature beside precipitation,
and keeps the hourly basin and sub-basin series that the date-index chains resample; see
[records for date-index chains](chain-records.md).

See the [artifact contracts](../basin-forcing-contracts.md) and [API reference](../reference/forcing-basin.md).
