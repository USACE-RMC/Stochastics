# Stochastics design

The distribution is `hydrostochastics`, the import package `stochastics` and the command line
`stochastics`. Every persisted format identifier is named `stochastics.*` ([data contracts](../contracts.md)).

## Scope

Stochastics owns gridded rainfall IO, storm catalog construction, transposition sampling,
exposure weights, extrapolation limits, isopercentile normalization, arrival rates,
precipitation-frequency inputs, forcing uncertainty products and the frequency-curve
post-processor. It never knows which engine runs the events: HEC-HMS, HEC-RAS, HEC-ResSim, SWMM
and any other model consume the same published products.

The scope covers every stochastic sampling decision of a flood simulation, for any runoff
model. The package makes every sampling decision —
magnitude stratification and within-bin weights, frequency-curve quantiles and areal reduction,
seasonality, pattern selection and scale factors, the transposition designs, secondary-source
and record resampling, the knowledge-uncertainty outer loop — and emits versioned event recipes.
Whoever holds the patterns or records applies a small scale-or-index kernel to each recipe row
and routes the event; when the package itself holds or imports the pattern data, it can
materialize the forcing instead. Routed responses return to the package, whose post-processor
assembles the frequency curves. Model physics (routing, reservoir operations, meteorologic
bookkeeping) stays with the model, and model-held distributions (starting pools, fragility and
rating curves, parameter ensembles) stay model-held: the package supplies the uniforms, seeds,
percentiles and row numbers that drive them. Researchers contribute new stochastic methods in
Python, and every model that reads recipes receives them without a second implementation.

## Package layout

| Subpackage | Covers |
|---|---|
| `stochastics.geometry` | Grids, polygons, exact rasterization, cell-weight masks, valid placement regions, circle intersections |
| `stochastics.catalog` | Catalog storms and storm catalogs, fingerprints, the catalog blob format, stormhub, GeoPackage and GeoJSON readers, stratification, catalog and rate bootstraps, observation histories |
| `stochastics.transposition` | Response kernels, exact enumeration, depth tables, storm patterns, the prepared-kernels cache, sampling designs, the analyzer, the arrival-rate calibrator, the assembler, pattern scaling and templates |
| `stochastics.sampling` | Rainfall parents, magnitude stratification, the IID event sampler, parent strata, event products, the annual Poisson consumer |
| `stochastics.frequency` | GEV fitting, parameter sampling, record-length matching, expected curves, tabular and model curves, areal reduction, critical duration, and the Atlas 14 data plane |
| `stochastics.uncertainty` | Exact rainfall curves, complete-year bootstrap, circular jackknife, smaller samples, Beta intervals at an explicit effective event count, fitted parents, portable rainfall products |
| `stochastics.gridded` | The AORC data plane: fetch, cache, decode, accumulation, the FFT placement scan, candidates, products, basin scans, the stormhub-compatible mirror |
| `stochastics.cli` | The `stochastics` command line |
| `stochastics.postprocess` | The model-agnostic frequency-curve post-processor: weighted per-event responses joined to their recipe, the four measures (stratified annual, annual maximum, Poisson events, enumerated pairs), realization ensembles, year-block bootstrap, circular jackknife and Beta intervals at an input effective record length, writing the frequency-curve results contract |
| `stochastics.chains` | The date-index chain sampler: season-conditioned, multi-site-coherent block bootstrap, Lall–Sharma nearest-neighbour successor chains and the stationary bootstrap, emitting indices into a record rather than values |
| `stochastics.recipe`, `stochastics.responses` | The event recipe and routed-response contracts: dataclasses, Parquet readers and writers, fingerprints, and views onto the existing event manifest and sampling products |
| `stochastics.apply` | The apply kernels a pattern holder runs on a recipe row (storm and hydrograph pattern scaling, date-index gather, transposition) and the materialization adapters over them (`stochastics.apply.materialized`) |
| `stochastics.knowledge` | The knowledge-uncertainty outer loop: epistemic percentiles, source draws and their recipe layout |
| `stochastics.records` | Record readers for the chain sampler: AORC basin series, USGS NWIS, GHCN-Daily and CSV |
| `stochastics.contracts` | The standalone interchange tables a model and this package exchange beside the event recipe |
| `stochastics.domain` | SLAM transposition domains around a watershed |
| `stochastics.exports` | Writers for the formats other models read: HEC-HMS grid and meteorologic files, storms tables, HEC-DSS records, NetCDF archives and STAC trees |
| `stochastics.normalization` | Isopercentile (Atlas 14 normal-grid) normalization of transposed storms |

## Principles

- **Reproducibility.** Kernels use gathers and sequential reductions in a declared order, never
  BLAS matrix products. Cross-platform acceptance follows the per-artifact byte, tolerance,
  projection and message rules in [determinism](../determinism.md). Random streams are seeded and named. The package takes
  its numerical primitives from RMC.Numerics,
  loaded through pythonnet from the shared `pynumerics` wheel; distributions, stratification,
  Latin hypercube designs, percentiles, root finding and the ensemble summaries are one
  shared implementation rather than a Python twin of it, and a missing primitive is
  added to RMC.Numerics, never reproduced here. The compiled numba kernels stay, and RMC.BestFit is
  planned behind an optional `bestfit` extra.
- **Verification.** Each method is verified against closed forms, independent implementations and plain
  Monte Carlo with a known truth; the [technical reference](../technical-reference/index.md) labels the evidence.
- **Stable formats.** Product files follow the versioned [data contracts](../contracts.md); a
  format change is a new contract version. Existing format identifiers survive the rename byte
  for byte.
- **No equivalent record length.** The package never estimates an equivalent record length for a
  storm catalog; Beta intervals take the effective event count as an explicit input. The one scoped
  exception is the study's `erl` step (`stochastics.study.sst_steps.erl`), a provisional and
  unqualified diagnostic with known failure modes; a replacement measure is planned
  ([Effective record length (provisional)](../technical-reference/effective-record-length.md)).
