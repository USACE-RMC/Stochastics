# Trinity River above Dallas: the forcing half of the storm-transposition stack

This example prepares the forcing of the Trinity River above Dallas HEC-HMS model
(121 elements, 43 sub-basins, 11 reservoirs) against the 1,378-storm Trinity AORC
catalog, in pure Python (`stochastics` alone, no .NET): the staged geometry, the
archive scan chain and its products, the catalog-coverage gate, the frozen pins
(p_hit, the exact C_geom sweep, the valid placements), the exactly calibrated
arrival rate and the a-priori exceedance curve, and the fixed-basin areal reduction
and historical templates. The routed half (the uniform storm-transposition run, the
exact pair-strata importance runs and the year-block catalog bootstrap, which route
events through a routing model) lives with the model that routes them; it binds the same catalog and geometry.

Every statistical parameter lives in [`dallas.toml`](dallas.toml); the committed
[`records/`](records/) are identity-gated: a rerun must reproduce them byte for byte
or fail loudly. The routed records (`*_uniform_*`, `*_is*`, `*_bfast*`, `*_bfull*`,
the comparisons and `trinity_dallas_et_normals.csv`) are produced by that routing run
and copied here unchanged. They name the catalog by the identifier it had when they
were computed, before the fingerprint strings took their present values; the storms are
the same:

| Catalog | In the routed records | Now |
|---|---|---|
| Trinity | `408a56583bf1...` | `96cd0cf2e415...` |
| Trinity at the calibrated rate | `092328a95c73...` | `d4e3eb495b1a...` |

## The staged geometry

[`gis/`](gis/) holds the staged geometry the scripts read: the dissolved watershed
boundary, the transposition domain, the Grapevine boundary and the staging manifest
(sources, SHA-256 digests, areas, gate results), copied byte for byte from the
HEC-HMS model tree (`HEC-HMS Models/Trinity River Abv Dallas/gis`). The 43
sub-basin polygons (16 MB) are not copied: the scripts that need them take the
HEC-HMS model tree (`--subbasins-dir`, `--hms-dir`, `--repo`).

- **`stage_geometry.py`** stages the 43 sub-basin polygons, the dissolved watershed
  boundary and the transposition domain from the source shapefile into the HEC-HMS
  tree's `gis/` as CRS84 GeoJSON, alias-matched to the `.basin` element names and
  gated on exact areas:

  ```powershell
  python examples\trinity_above_dallas\stage_geometry.py --source "<maps>\Trinity WAT Final Basins.shp" `
    --hms-dir "<models>\HEC-HMS Models\Trinity River Abv Dallas" --domain <transposition-domain.geojson>
  ```

- **`stage_grapevine_boundary.py`** dissolves the seven Grapevine sub-basins into
  `gis/grapevine-boundary.geojson` and records it in the manifest
  (`--repo <folder holding HEC-HMS Models>`).

## The chain, in order

1. **The forcing chain** ([`chain/run_dallas_chain.ps1`](chain/run_dallas_chain.ps1),
   the `stochastics gridded` command): fetches AORC, builds the above-Dallas scan
   geometry, scans the kernel, ranks storms and writes the scan products; the work
   directory and products land under the machine data root (`STOCHASTICS_TRINITY_DIR`,
   default `~/stochastics-data`), which also holds the Trinity catalog blob
   `trinity/trinity.catalog` (47.9 GB, built by `stochastics gridded catalog`).
2. **`preprocess.py`** (`coverage`, `pins`, `products`, `calibrate`, `all`):
   - `coverage`, the catalog-coverage gate (top 50 within 48 h, top 100 within 72 h);
   - `pins`, one full catalog bind (`load_blob`, about 49 GiB resident; the script
     gates on 40 GB available) and the pure analyzer's diagnostics, asserting every pin
     frozen in `dallas.toml`;
   - `products`, the scan products with the C_geom ceiling row, adopted into
     `records/` (`--pins-from-record` reads the pin from `records/trinity_dallas_pins.csv`
     and needs no bind);
   - `calibrate`, the exact enumeration of every (storm, placement) basin-average depth
     through the pure response kernels, the anchor severities, the calibrated arrival
     rate (`lambda_hat = 22.178/yr`) and the a-priori curve.

   ```powershell
   python examples\trinity_above_dallas\preprocess.py coverage
   python examples\trinity_above_dallas\preprocess.py products --pins-from-record
   python examples\trinity_above_dallas\preprocess.py all
   ```

## Fixed-basin ARF and historical templates

[`basin_forcing.py`](basin_forcing.py) uses the cached AORC archive to assess
24/48/72-hour empirical grid-cell-to-basin ARFs and extract the five largest
non-overlapping historical 72-hour basin storms. It writes separate work products,
downloads nothing and needs no catalog bind:

```powershell
python examples\trinity_above_dallas\basin_forcing.py --cache-dir "$HOME/stochastics-data/cache" --out out/trinity-basin
```

The default output has one named aggregate subbasin, suitable for basin-wide
assessment and inspection. `--subbasins-dir` requires a valid partition whose names
and physical areas match the target model. The 43 staged polygons fail that strict
partition check: absolute overlap/gap area totals 0.073 km² (0.000466% of the
watershed). Source GIS reconciliation is required before exporting templates to the
43-subbasin model; the adapter does not silently adjust boundaries or rainfall. This
qualification concerns the fixed-basin partition contract and does not alter the
SST records.

See the [basin forcing guide](../../docs/guides/basin-forcing.md).

## What the forcing half produces

| Product | Where | Contract |
|---|---|---|
| `observed_ams_trinity-dallas.csv`, `transposed_max_trinity-dallas.csv`, `scan_crosscheck_trinity-dallas.csv` | `records/` (identity-gated) | the scan products |
| `trinity_dallas_coverage.csv` | `records/` (identity-gated) | the catalog-coverage gate |
| `trinity_dallas_pins.csv` | `records/` (identity-gated) | the frozen pins |
| `trinity_dallas_calibration.csv`, `trinity_dallas_apriori_curve.csv`, `trinity_dallas_run_config.csv` | `records/` (identity-gated) | the calibration, the a-priori curve, the preprocessing configuration |
| the scan geometry, checkpoints, candidates, statistics, ranking | `<data root>/trinity-dallas/` | the archive data plane (`docs/contracts.md`) |
| `assessment.json`, `trinity-top-five/` | `--out` of `basin_forcing.py` | the basin ARF assessment and the pattern templates |
