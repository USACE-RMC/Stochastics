# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Persisted data contracts carry their own
identifiers and versions ([Data contracts](docs/contracts.md)); a package release never changes the bytes
of an existing contract version.

## 0.1.1 - Unreleased (alpha)

### Fixed

- Saved water-year layouts reject a measure with another pseudo-year count or count law. A different
  Poisson rate on the same layout warns unless `allow_rate_override=True` states the scenario. Annual
  and IID tables built from unequal event contributions without `log_weight` values warn.
- Year resampling retains annual likelihoods, distinguishes signed maxima from empty years and
  evaluates count ratios in log space. Cell interval estimates use the observed annual jumps.
  Recompute affected curves, bands and deletion diagnostics from saved responses.
- Predictive summaries retain missing and skipped mass. Rare-event effective sizes, coupled
  probabilities and large-trial binomial masses handle extreme scales.
- Coupled year layouts document allocation given the shared years, activities and class totals.
  Binomial rate limits now identify their conditioning on the fitted trial count.
- Validate grid registration, integer identifiers, dates, selection and proposal support, tail
  samples, harmonic orders, consistent capacity seeds and spatial lag availability before use.
- Hourly forcing reads validate timestamps, columns, masks and counts, and preserve unaffected
  sub-basins when filling gaps. Basin averages validate their areas. Storm diagnostics include
  complete years without storms, and the threshold ladder leaves a block resample with no exceedance
  out of that threshold's bands. Recompute affected diagnostics.
- Water-year cell estimates for stratified SST and rainfall-frequency recipes retain the full within-bin
  importance correction. Point estimates and year resampling use the design's bin probabilities. Ordinary
  estimation refuses a conditional pattern ratio when the magnitude correction is self-normalized.
- Ordered probability slices are assigned with a separate seeded shuffle within each stratum. Regenerate
  affected multi-cell recipes before routing. Existing event rows and forcing draws keep their order.
- Dated rainfall-frequency recipes can read antecedent conditions from their assigned water years.
  Lay out cells before drawing initial conditions or fragility capacities. Reassigning existing draws
  to different years is refused. Estimate with the source recipe when routing through a view.
- Automatic CLI postprocessing respects the recipe's water years, pseudo-years and annual or Poisson law.
  Parent-event products supply their saved event rate and probability boundaries. The Poisson cell
  estimator refuses to replace an explicitly different arrival law.
- Event effective size handles both zero target mass and contributions whose squares underflow.
- Fragility probabilities and capacity triggers evaluate independent modes and site downscaling at
  the requested load. A positive first probability is an atom at the first load. A composed curve
  is saved with its components as record version 0.1.1 of `stochastics.fragility.response-curve`;
  a table stays 1.0. Reroute simulations that used affected triggers.
- Actual year layouts of nominal single-stratum SST recipes use their assigned rate and year maxima.
  Integration cells reject predictive mixtures and the annual any-hit reduction. RRFT record weather
  respects each cell's water year.
- SST standard errors account for the normalized parent magnitude shares under a conditional
  pattern tilt, including redistribution of missing responses. Cell results identify normalization,
  count law, pseudo-years, effective rate and explicit mass overrides.
- Bootstrap weighting validates storm indices, exposures, counts and stratum assignments before use.
  Arrival probabilities, AEP grids below 1e-16, inversion, cell weights and effective sizes handle
  extreme tails and weight scales.

## 0.1.0 - 2026-12-16 (alpha)

The first public release of Stochastics (distribution `hydrostochastics`, import package and command `stochastics`).
It is an **alpha**: the methods are verified and documented, but the Python interface, the command line and the study
file may still change between 0.x releases ([Stability and deprecation](docs/development/stability.md)). Persisted data
contracts are versioned on their own and are not changed in place.

Stochastics makes every stochastic sampling decision of a flood-frequency simulation and emits event recipes that any
routing model applies; it never routes a basin itself. Its numerical primitives come from
[RMC.Numerics](https://github.com/USACE-RMC/Numerics) through `pynumerics`, on the .NET 10 runtime.

### Added

- **Storm catalogs and forcing data.** Storm catalogs from the NOAA AORC archive (fetch, decode, accumulation and the
  FFT placement scan), stormhub, GeoPackage and GeoJSON catalog readers, basin forcing, isopercentile normalization
  against precipitation-frequency grids, automatic selection of historic storms, records for date-index chains, and
  the catalog blob format with its fingerprints.
- **Transposition domains.** SLAM transposition domains (`stochastics.domain`, ported with their licences) and the
  valid-centroid region of the transposition domain.
- **Storm transposition.** Exact basin-average depths of every storm at every valid placement, uniform,
  enumerated-depth and parametric transposition designs, extrapolation limits, arrival-rate calibration, importance
  sampling over water-year cells and site mixtures, and the depth-frequency analyzer.
- **SST studies.** The study runner from a study file to its products and report page, and the commands that run a
  study and build its curves.
- **Precipitation frequency.** NOAA Atlas 14 extraction, areal reduction, GEV fitting, record-length matching,
  expected curves, regional precipitation frequency from GHCN-Daily, dam screening and standard design storms.
- **Event recipes.** Rainfall-frequency (Mode 2) and volume-frequency (Mode 1) recipes with fixed sampling plans,
  nonparametric drivers, secondary sources and materialized forcing, and the interchange files the cloud-compute model
  runners read.
- **Frequency curves from routed responses.** The post-processor that turns any model's per-event responses into
  weighted frequency curves, with their uncertainty products, importance-versus-naive comparisons, per-realization
  curves and observed annual maxima overlays.
- **Forcing uncertainty.** Exact rainfall curves, the complete-year bootstrap and Beta intervals.
- **Reproducibility.** Named random streams and a fixed reduction order make results bitwise reproducible
  ([Determinism](docs/determinism.md)).
- **Migration notes** from the cloud-compute plugins this package replaces, from RMC-RFA and from RRFT
  ([Migration](docs/migration/index.md)).

### Experimental

These methods are refused unless the caller opts in (`experimental=True`, or `experimental: true` in a study file;
the smaller sample has the keyword only), and every product they make is labelled `"experimental": true`:

- **GROW transposition domains** (`domain: {method: grow}`), and the regional parent read on a grown domain. GROW
  ships experimental: its verification ([GROW domains](docs/technical-reference/grow-domains.md)) did not qualify it
  for general use. The opt-in applies to studies; the direct interface, `stochastics.domain.grow`, runs without it.
- The fixed-threshold fitted parent (`parent: {kind: catalog-poisson-gpd}`).
- The circular year jackknife and the complete-year smaller sample.

### Known issues

- RMC.Numerics maps a uniform draw of exactly zero (about once in 2^32 draws) to a standard normal value of about
  -38.47 in its multivariate normal and Student-t samplers. Every use of those samplers in Stochastics detects a seed
  that would draw a zero uniform and takes another derived seed, so no Stochastics result holds such a value.
  Code that calls the RMC.Numerics samplers directly is not protected.
