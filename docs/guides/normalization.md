# Isopercentile normalization

A storm moved from where it fell to a new place keeps its depths unless something rescales them. Where the
climatology differs across a transposition domain (a wet coast and a drier interior, say), the usual remedy is the
**isopercentile** ratio: a transposed depth is multiplied, cell by cell, by the normal depth at the new cell over the
normal depth at the cell where it fell, so it keeps the percentile of the local climatology it had. The normal grid
is one duration and one statistic of the annual maxima: a quantile at one annual exceedance probability, for example
the NOAA Atlas 14 72-hour 1 % depths, or each cell's mean annual maximum. Only ratios are used, so the grid's units
cancel.

## Which statistic

A quantile grid keeps a storm's percentile exactly at its own AEP. The mean annual maximum is the index of the
index-flood method (Dalrymple 1960; Hosking and Wallis 1997, section 1.3): a site's quantile is its index times a
growth curve the region shares, so wherever two places share the growth curve the ratio of their means is the ratio
of every quantile, and no AEP is assumed. The two kinds differ only where the growth curve changes across the domain,
which is what a homogeneity test of the domain (Hosking and Wallis's H1) looks for. A study's `normal_grid` chooses
among Atlas 14 at a return period (`atlas14-100`, the default where Atlas 14 covers the catalog), AORC GEV quantiles
(`aorc-2`, `aorc-10`) and the AORC mean annual maximum (`aorc-mean`, the default elsewhere).

```python
from stochastics.geometry import Grid
from stochastics.normalization import NormalGrid

grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070")
index = NormalGrid(grid, [4.0, 8.0], 72.0, None, "in", statistic="mean-annual-maximum")
print(index.statistic, index.annual_exceedance_probability)    # mean-annual-maximum None
```

`stochastics.normalization` makes this a property of the catalog: every stochastic decision (the enumeration, the
depth tables, the designs, the analyzer, the arrival-rate calibration) reads normalized depths. The full contract is
on [stochastics.normalization](../reference/normalization.md).

## Normalize a catalog

`normalize_catalog` divides each storm block by the normal grid at its observed cells and stores the normal grid as
the catalog's climatology-adjustment grid, which the response kernels multiply into the watershed weights. A
two-cell example makes the arithmetic visible:

```python
from datetime import datetime

import numpy as np

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import Grid
from stochastics.normalization import NormalGrid, normalize_catalog

grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070")
storm = CatalogStorm(np.array([[[2.0, 4.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 3.0, 10.0)
catalog = StormCatalog(grid, [storm], 10.0, 1.0, 1.0)

normal = NormalGrid(grid, [8.0, 16.0], 72.0, 0.01, "in", source="example 72-hour 1 % grid")
normalized = normalize_catalog(catalog, normal, applied_by="stochastics")
print(normalized.catalog.storms[0].block.ravel().tolist())     # [0.25, 0.25]: the storm over the normal grid
print(normalized.catalog.climatology_adjustment.tolist())       # [8.0, 16.0]: multiplied back at the new cells
print(normalized.record.applied_by, normalized.record.duration_hours, normalized.record.annual_exceedance_probability)
```

The record (`normalized.record`, an `IsopercentileNormalization`) names the normal grid by fingerprint, its source
and file hash, and the fingerprints of the catalog before and after; `NormalizedCatalog` refuses a catalog the record
does not name. `normalize_catalog` refuses a catalog that already carries an adjustment (the ratio would apply twice)
and a catalog whose arrival rate was calibrated on unnormalized depths: calibrate after normalizing.

In a study the normal grid comes from a raster: `read_normal_grid(path, catalog.grid, duration_hours=72, annual_exceedance_probability=0.01, units="in")` warps one band onto the
catalog grid (the `geo` extra) and records the file's SHA-256. Give it `margin_cells` when the storms move further
than the catalog grid reaches. A catalog larger than memory is normalized storm by storm with `normalize_blob`.

## Who applies the ratio to the exported storms

The sampling decisions always read the normalized catalog. The storms the runoff model reads are normalized on one
side only, named by `applied_by`:

- `"stochastics"`: the package writes scaled storms (`normalized_storm_block` for a catalog block,
  `normalized_shg_grids` for HEC-DSS SHG grids), and the runoff model must not apply a bias grid;
- `"hec_hms"`: the raw storm is exported and HEC-HMS applies the ratio through its bias grid, which is the normal grid
  unchanged:

```python
from stochastics.normalization import hms_bias_grid

for_hms = normalize_catalog(catalog, normal, applied_by="hec_hms")
print(hms_bias_grid(normal, for_hms.record).tolist())
```

`require_single_application(record, hms_applies_bias=...)` refuses a run whose HEC-HMS meteorologic model applies a bias
grid when the package already scaled the storms, or applies none when it did not: the ratio is applied exactly once.
