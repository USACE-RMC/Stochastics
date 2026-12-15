# stochastics.normalization

Isopercentile normalization of transposed storms by a precipitation-frequency normal grid: the
HEC-HMS bias-grid ratio. A storm moved from its observed cells to new cells is rescaled cell by
cell by the normal grid (one duration and one annual exceedance probability, for example the Atlas 14
72-hour 1-percent depths the HEC-HMS runner stages as its `normalization-file`) at the new cells over
the observed cells, so a transposed depth keeps the percentile of the local climatology it had where
it fell. Only ratios are used, so the grid's units cancel.

## The producer

`normalize_catalog` is the producer of a catalog's `climatology_adjustment` grid. The response
kernels hold the watershed fixed and read each storm under a shifted watershed, so the ratio
`A(c) / A(c + d)` of watershed cell `c` at placement offset `d` depends on the placement. It
factors exactly into a per-storm and a per-cell part:

- each storm block is divided by the normal grid at its observed cells, once, and stored as float32;
- the normal grid itself becomes the catalog's `climatology_adjustment` grid, which the kernels
  multiply into the watershed and sub-basin weights.

The kernels' basin-average depth then is `sum_c w_c A(c) / A(c + d) S(c + d) / sum_c w_c` for every
placement, step and sub-basin, so the enumeration, the depth table, the designs and their strata,
the analyzer and the arrival-rate calibrator see normalized depths unchanged. The single float32
rounding of the divided block bounds a normalized depth's departure from the exact ratio by a relative
`2**-23`. `ratio_direction="source_over_destination"` gives the reciprocal ratio (the block is
multiplied, the adjustment grid is `1 / A`).

`normalize_catalog` keeps every other catalog field: footprints, dates, step hours, sources, source
basin-average depths (the catalog's identification and ranking statistic) and exposure years, the
record length, the nominal-occurrence grid and a record-count or user-specified rate. It refuses a
catalog with a calibrated rate (calibrate after normalizing) and a catalog that already carries a
climatology adjustment.

`NormalGrid` holds the values on the catalog grid, or on a wider grid aligned with it (the same cell
sizes and CRS token, its origin a whole number of cells away, covering every catalog cell), and refuses
a cell that is not positive and finite: a grid with gaps would leave transposed depths undefined, so it
is refused rather than filled. `normalize_catalog` uses the values at the catalog's own cells.
`read_normal_grid` warps one band of a raster (GeoTIFF, Arc/Info ASCII grid) onto the catalog grid,
widened by `margin_cells` on every side when asked, through `rasterio.warp.reproject` (the `geo`
extra): `average` resampling by default, `bilinear` or `nearest` on request. It records the file's
SHA-256.

**Moved cells and the normal grid's extent.** The ratio of a moved storm cell needs only the normal
depths at its observed and its new cell, so `normalized_storm_block` and `normalized_shg_grids` test
the normal grid's extent, not the catalog grid's: under `outside_grid="refuse"` (the default) they
refuse a storm only when a cell moves off the normal grid, and under `"unit_ratio"` they leave exactly
those cells unscaled. A catalog whose grid only just covers its storms (the covering grid
`stochastics gridded catalog` writes) therefore needs a normal grid that reaches as far as its storms
move, for example `read_normal_grid(..., margin_cells=m)`; with a normal grid on the catalog grid itself
the rule is the catalog grid's, as before.

`normalize_blob` is the streaming form for a catalog larger than memory: it maps the source blob, normalizes
one storm block at a time, copies any temperature blocks byte for byte, and writes the blob that loads to the
catalog `normalize_catalog` builds. Two options serve a study's catalog:

- `patch` maps a storm index to the `(step, row, column, value)` arrays of its QA/QC corrections, cell-hours of the
  storm's block. Each is written into the block before the divide, so the blob holds the corrected storms the study
  measured. The default provenance counts the patch's cell-hours and storms. A storm the catalog lacks, a cell-hour
  outside its block or a depth that is negative or not finite is refused before anything is written.
- `codec` is `float32` (the default) or `zstd-f32`, one zstd frame of each block's float32 bytes. The compressed blob
  is lossless, with the float32 blob's fingerprints. `zstd-u16` is refused: a divided block is no longer whole counts
  times one scale, so 16-bit counts would round it.
- `temperature_gap_fill="hour-day-cell"` fills an unfilled co-catalog's temperature as `fill_daily_gaps` does, and
  records the rule. Each finite cell-day of an unfilled block is a whole day's mean, so a cell missing from every day
  takes, each day, the nearest cell with a value: the rule's result exactly. A cell missing on only some days needs
  the hourly counts the rule reads, so such a source is refused before anything is written.

## Who applies the ratio

The stochastic decisions are always made on the normalized catalog. The storms the runoff model reads
are normalized on one side only:

| `applied_by` | Exported storm | HEC-HMS bias grid | Helper |
|---|---|---|---|
| `stochastics` | `normalized_storm_block` (a catalog block) or `normalized_shg_grids` (the HEC-DSS SHG grids): each observed cell `x` times `A(x + m) / A(x)` for the storm's move `m` | off | `storm_displacement` gives `m` from a placement, `storm_reach` the largest move of any placement |
| `hec_hms` | the unadjusted storm | the normal grid, unchanged and never scaled | `hms_bias_grid`, `require_bias_grid_file` |

`normalized_storm_block` keeps the block on the storm's observed footprint, so a writer that places
storms by a storm centre shifts it as before; it refuses a normalized catalog (the ratio would be
applied twice) and a normal grid the record does not name.

## Scaled HEC-DSS grids

`stochastics.exports.dss.grids_from_extracted_storm` accepts only depths on the AORC count lattice, so
the ratio cannot be applied to an extraction before the grids are built. `normalized_shg_grids` scales
the built precipitation grids instead:

```text
normalized_shg_grids(grids, catalog, storm_index, displacement, normal, record, *, outside_grid="refuse")
```

`grids` are the unadjusted `ShgGrids` of the storm on its catalog footprint; `catalog` is the unadjusted
or the normalized catalog the record names (only the grid and the footprint are read), whose grid must
be made of whole 4-km SHG cells with the grids' lower-left cell at the footprint. Each cell with data
becomes `float64(float32(k * 0.10000000149011612)) * ratio`: the binary32 millimetres an extraction and
a millimetre catalog block store, times the binary64 ratio `normalized_storm_block` uses (one private
computation serves both). The result therefore equals `normalized_storm_block` bit for bit on every
cell with data whenever the catalog block holds the extraction's binary32 millimetres (tested on 14,850
cells over three storms and 30 moves); cells without data stay NaN. Compared with multiplying the
binary64 AORC value itself, the written binary32 cells differ by at most one binary32 step (2,300 of
those cells differ by one), and a cell whose ratio is 1 writes exactly the unscaled binary32 cell.

It refuses grids whose values are not decoded AORC values (grids scaled already: a second application),
temperature grids (temperature is never scaled), a record HEC-HMS applies, and a catalog or normal grid
the record does not name.

## Applying it twice

- `normalize_catalog` (through `require_unnormalized`) refuses a catalog that already has a
  climatology-adjustment grid, from this producer or another.
- `require_single_application(record, hms_applies_bias=...)` refuses a run in which this package
  scales the storms and HEC-HMS also applies a bias grid, and a run in which HEC-HMS is to apply it
  and does not.
- `require_bias_grid_file` refuses a file for HEC-HMS whose SHA-256 is not the one the catalog was
  normalized with.

## The record

`IsopercentileNormalization` is the `stochastics.normalization.isopercentile` 1.0 record (its `contract`
key). It names the producer (`isopercentile`, layout `1.0`), who applies the
ratio, its orientation, the normal grid by content fingerprint (and file SHA-256 when read from a
file), its duration, probability and units, and the content and rainfall fingerprints of the catalog
before and after. `to_dict` and `from_dict` give its JSON form.

## What changes

The test matrix normalizes a six-storm catalog on a 5 x 16 block of the 0.05-degree Atlas 14
lattice over the Blakely watershed by the recorded Atlas 14 depths of four (duration, AEP) cases
(24 h and 72 h at 1 percent, 72 h at 10 and 50 percent) and pins the effects:

| Quantity | Effect |
|---|---|
| Exposure weights, valid placements | unchanged, bit for bit |
| Return-period caps (point, exposure-weighted, exposure-window) with the record-count rate | unchanged, bit for bit |
| Depths at the identity placement | preserved to a relative `2**-23` (largest observed 2.4e-8) |
| Ratio of each transposed cell depth to the local normal depth | preserved (the isopercentile property) |
| Enumerated depths | changed: per pair by a factor of 0.930 to 1.076 |
| Depth strata (K = 4, tail masses 0.4 to 0.01) | changed: boundaries 1.281, 4.042, 5.615 become 1.255, 3.911, 5.921 at 72 h 1 percent; pair counts 159/100/8/2 become 158/100/10/1 |
| Geometry ceiling `C_geom` | changed: it is the largest normalized depth, +4.7 to +7.6 percent |
| Calibrated arrival rate (anchors 1.3 in at 20 years, 4.0 in at 100 years) | changed: +0.10 to +0.47 percent |

The geometry ceiling is not a geometry-only quantity: `C_geom` is the largest basin-average depth
over every storm and valid placement, so it is computed on normalized depths and moves with them. Its
change is accepted and pinned per case rather than held fixed. The return-period caps stay fixed only
while the arrival rate does: a rate recalibrated on normalized depths moves the exposure-weighted cap
through the rate.

A spatially uniform normal grid changes nothing, bit for bit.

::: stochastics.normalization.isopercentile

::: stochastics.normalization.raster
