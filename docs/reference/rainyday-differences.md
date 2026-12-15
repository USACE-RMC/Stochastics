# RainyDay and Stochastics: documented differences

RainyDay is the stochastic storm transposition program of the Hydroclimate Extremes Group
(`HydroclimateExtremesGroup/RainyDay`, the RainyDay2 code base). This page maps every option card
of its driver and the routines behind them, at commit `90d88d0` ("Storm_placement_fix", pull request
32), to what Stochastics provides: an equivalent, a deliberate difference, or nothing. Features
marked **not supported** are not part of this release, and nothing here is planned as a RainyDay
reimplementation; a catalog or study that needs one of them still needs RainyDay.

References are to `Source/RainyDay_Py3.py` (the driver, a script whose cards are read in order,
cited by card and line) and `Source/RainyDay_utilities_Py3/RainyDay_functions.py` (cited by
function). The driver itself refuses several of its documented options at this commit (it exits
with a message); those rows say so.

The comparisons on this page are code readings and the measured parity records listed under
[Evidence](#evidence). None of them is a scientific validation of either program on real storms.

## Catalog construction

| RainyDay | Where | Stochastics | Status |
|---|---|---|---|
| `CREATECATALOG`, `RAINPATH`, `CATALOGNAME`: build a storm catalog from daily NetCDF rainfall files | driver lines 184-217, 612-617; catalog loop lines 1150-1210 | `gridded.scan.run_scan` over the AORC chunk cache, `gridded.storms.select_top_storms`, `gridded.assemble.assemble_catalog` | equivalent function, different input: Stochastics reads the AORC Zarr archive (anonymously or through a credentialed mirror), not a directory of daily files; `exports.rainyday.export_rainyday_archive` writes the daily files RainyDay reads |
| Storm identification: for every time step the trailing `DURATION` window sum, best watershed placement by `catalogFFT_irregular` (`scipy.signal.correlate` of the rainfall with the watershed mask, `argmax`) | driver lines 1162-1182; `RainyDay_functions.py:catalogFFT_irregular` | `gridded.scan.run_scan`: exact integer window sums of the stored counts at every hourly start, two kernels (the stormhub binary kernel and the area-fraction kernel), year checkpoints | intentional difference: exact sums, so equal depths tie deterministically (first placement in scan order); RainyDay's correlation is floating point and breaks ties by rounding |
| Missing values: negative rainfall set to NaN, then `nansum` (missing counts as zero) | driver lines 1158, 1168 | the scan's decode conventions: a missing count contributes zero to every window sum, and each window records its missing and partial stamp counts (contracts Section 2.3) | equivalent arithmetic; Stochastics also reports how much of every window was missing, RainyDay does not |
| `NSTORMS`: the catalog keeps the N largest windows | driver lines 201-208, 1184-1200 | `select_top_storms(count=...)` | equivalent |
| `TIMESEPARATION`: a new window within the separation of a kept storm replaces it only if larger; otherwise the smallest kept storm is replaced | driver lines 816-818, 918-923, 1186-1200 | `select_top_storms(minimum_separation_h=...)`: greedy descending selection over the complete set of scanned windows, earliest start on a tie, every later pick at least the separation from every earlier one | intentional difference: RainyDay's catalog is one streaming pass, so a kept storm can be displaced by a larger neighbour that arrives later and its result depends on arrival order; Stochastics selects from the whole record at once |
| `DURATION`, `TIMERESOLUTION` | driver lines 241-256 | `duration_h` of the scan and the catalog; the grid step is the archive's hour | equivalent (hourly archive only) |
| `DOMAINTYPE` rectangular or irregular, `DOMAINSHP`, `AREA_EXTENT` | driver lines 382-458; `rastermask(..., "simple")` (binary, GDAL all-touched) | `geometry.rasterize.rasterize` (exact area fractions by polygon clipping) and `geometry.placements.valid_placements` | intentional difference: exact fractional cell weights instead of an all-touched binary domain mask |
| `DOMAINFILE` (a NetCDF domain mask) | driver lines 408-428: the driver exits ("This capability isn't tested") | none | not supported (RainyDay refuses it at this commit) |
| `POINTAREA` `watershed` with `WATERSHEDSHP`; the watershed mask is `rastermask(..., "fraction")` (10 by 10 sub-cell all-touched supersampling) | driver lines 278-286, 974 | the watershed polygon through `rasterize` | intentional difference: exact area fractions instead of a 1/100-cell supersampled fraction |
| `POINTAREA` `point`/`grid` (`POINTLAT`, `POINTLON`) and `box`/`rectangle` (`BOX_*`) | driver lines 287-304 | none: the area of interest is a polygon | not supported |
| `POINTAREA` `pointlist` (`POINTLIST`, IDF at many points) | driver lines 305-315: the driver exits ("untested in the refactored RainyDay") | none | not supported (RainyDay refuses it at this commit) |
| `EXCLUDEMONTHS`, `INCLUDEYEARS` (applied to the input file list, `createfilelist`, and to the stored catalog, lines 1360-1371) | driver lines 562-601 | the scan window (`first_start`, `last_start`); the catalog storms keep their dates for downstream month pools | not supported as card options (month exclusion and year lists are not catalog-building options) |
| `EXCLUDESTORMS` (drop listed storms from an existing catalog) | driver line 1312 | `catalog.catalog.StormCatalog` is immutable; a subset is a new catalog built by the caller, `truncate_to_top` keeps the deepest storms | not supported as an option |
| Forced storm dates | none in RainyDay | `gridded.assemble.parse_forced_dates`, `select_forced_storms` | Stochastics only (from storm-cloud's `specific_dates`) |
| `CATALOGACCELERATOR` (search a stride of placements) | driver lines 842-850 | none needed: every placement is scored; the stormhub-compatible lattice is a separate kernel | not supported (no stride option) |
| `DURATIONCORRECTION`: build the catalog at `max(72, 3·DURATION)` hours and take the largest `DURATION` sub-window at each transposed position (`rolling_sum`) | driver lines 769-812, 2236-2242, 2270-2273 | `transposition.depth_table.TranspositionDepthTable.create(kernels, peak_hours)`: the peak-duration depth inside each storm at each placement | equivalent in concept, not compared numerically; Stochastics does not lengthen the catalog by a rule, the catalog duration is the caller's |
| Catalog files: one NetCDF per storm (`writecatalog`, `readcatalog`) | `RainyDay_functions.py:writecatalog`, `readcatalog` | `catalog.blob` (`.stormcat`), `catalog.readers.read_stormhub_catalog`; `exports.rainyday` writes RainyDay's *input* archive only | not supported: Stochastics neither reads nor writes RainyDay's storm-catalog NetCDF |

## Transposition and resampling

| RainyDay | Where | Stochastics | Status |
|---|---|---|---|
| `TRANSPOSITION uniform`, rectangular domain: `np.random.randint` over every position of the sub-domain | driver lines 2245-2247 | `transposition.designs.UniformTranspositionDesign` over the valid placement set | equivalent; on a rectangular domain every position is valid on both sides |
| `TRANSPOSITION uniform`, irregular domain: uniform over the positions `xmask`, `ymask` where `correlate(domainmask, watershed > 0)` covers the whole binary watershed footprint | driver lines 2022-2027, 2258-2264 | `valid_placements`: a placement is valid when every shifted watershed cell weight is at most the domain weight there (plus 1e-12) | intentional difference in the cover rule: RainyDay tests a binary footprint against a binary all-touched domain; Stochastics tests exact fractional weights cell by cell, so the two valid sets can differ along the domain boundary |
| The cumulative-kernel placement search `numbakernel_fast`/`kernelloop` | `RainyDay_functions.py:numbakernel_fast`, `kernelloop` | `transposition.selection` (the placement index from one uniform, `placements[min(int(u·n), n − 1)]` for uniform designs) | intentional difference: for a uniform falling in a run of zero-weight cells, `kernelloop` returns the run's first cell, which lies outside the valid set (T5: 4,330 of 100,000 draws over the Duwamish placements). At `90d88d0` the driver no longer reaches this search for uniform transposition (it draws from `xmask`, above); it remains the routine of the kernel-based scheme, which this commit disables |
| `TRANSPOSITION nonuniform` (kernel density of catalog storm locations, `gaussian_kde`, smoothed by `mysmoother`) | driver lines 1502-1548, 2250-2256: the placement step exits ("Storm Placement fix has not been implemented for nonuniform transposition") | `StormCatalog(nominal_occurrence=...)` is stored, but validation refuses a non-constant grid | not supported (RainyDay refuses it at this commit) |
| `TRANSPOSITION user`/`manual` (a supplied placement PDF) | driver lines 324-326, 2267-2268: the driver exits | none | not supported (RainyDay refuses it) |
| `ROTATIONANGLE` (storm rotation in angle bins, Delaunay interpolation of the rotated field) | driver lines 733-765, 1959-1964, 2276-2300 | none | not supported |
| `RESAMPLING poisson`: storms per synthetic year from `np.random.poisson(n_storms / n_years)` | driver lines 259-270, 1930-1936 | catalog arrival rate (`m / n` by default, or calibrated with `transposition.rate.ArrivalRateCalibrator`) and the analyzer's Poisson synthetic years | equivalent; Stochastics also records the rate's source |
| `RESAMPLING empirical` (resample the observed storms-per-year counts) | driver lines 1946-1952 | `transposition.arrivals.EmpiricalYearArrivals`: the record's per-year counts, thinned to the operative rate (see [Storm-arrival count models](arrivals.md)) | equivalent when the rate equals the record mean; Stochastics also thins to a lower calibrated rate |
| `RESAMPLING negbinom` | driver lines 259-271 and 1938-1945: the driver exits | `transposition.arrivals.NegativeBinomialArrivals` (a Gamma year frailty, fitted by `fit_arrival_model`) | Stochastics only (RainyDay refuses it) |
| Storm choice: `np.random.randint(0, nstorms)` for every storm of a synthetic year | driver lines 1967-1969 | exposure-weighted storm selection (`transposition.selection`); equal exposures reduce to uniform | equivalent under equal exposure |
| `SEASONALSAMPLING` (a day-of-year CDF; the catalog storm nearest a sampled date) | driver lines 823-837, 1971-1998 | storm months drive seasonal pools downstream; no day-of-year weighting of the catalog draw | not supported |
| Random numbers: the global legacy NumPy generator seeded once with 0 (`np.random.seed(initseed)`) | driver lines 854-855 | named, content-derived streams (`stochastics.random.generator`, `MersenneTwister(derive_seed(master, stream))`), recorded in every recipe | intentional difference: every draw is reproducible from the recipe's master seed and stream name, and independent of the order other options draw in |

## Rescaling and intensity

| RainyDay | Where | Stochastics | Status |
|---|---|---|---|
| `ENHANCEDSST deterministic` (ratio rescaling by a precipitation distribution file) | driver lines 341-369, 2065-2140; `RainyDay_functions.py:SSTalt` | `normalization.isopercentile.normalize_catalog` (an Atlas 14 normal-grid ratio applied to the catalog) | different method: Stochastics rescales the catalog by a normal-grid ratio before transposition; it does not rescale each transposed storm by local intensity statistics |
| `ENHANCEDSST stochastic` (a lognormal multiplier per draw, capped at 1.5) | `SSTalt` (`maxmultiplier = 1.5`, `rquant`) | none | not supported |
| `ENHANCEDSST dimensionless` (after Nathan et al. 2016) | driver lines 371-379, 2048-2063; `SSTalt_normalized`, `Normalized_SST_write` | none | not supported |
| `INTENSDISTR` (multiply the annual maxima by draws of a user GEV) | driver lines 657-667, 2495-2498 | `transposition.designs.ParametricTranspositionDesign` (a GEV parent stratified by magnitude, storms as patterns) | different approach: Stochastics scales storm patterns to sampled parent magnitudes; it has no multiplier card |
| Areal-reduction draws for `point` areas (`arfval`, exponential or gamma) | driver lines 2376-2391 | areal reduction for the rainfall-frequency driver (`frequency.arf_table`) | not supported for SST |

## Frequency analysis and outputs

| RainyDay | Where | Stochastics | Status |
|---|---|---|---|
| `NYEARS`, `NREALIZATIONS` | driver lines 228-239 | `transposition.analyzer.StormTranspositionAnalyzer` synthetic years; recipes carry realizations | equivalent (different form) |
| `FREQANALYSIS`, `CALCTYPE ams` | driver lines 498-506, 622-635, 2472-2474 | the analyzer's AMS read and its per-storm weighted read | equivalent function |
| Plotting position: the sorted annual maxima take exceedance probabilities `linspace(1, 1/n, n)` | driver lines 2453-2455 | Weibull positions `i / (n + 1)`, interpolated linearly in the normal score | intentional difference |
| `CALCTYPE pds` (the largest `NYEARS` storms over all synthetic years) | driver lines 2475-2478 | none | not supported |
| `UNCERTAINTY ensemble`, a quantile range, or `all_realizations`: spread of the realizations' curves | driver lines 682-706, 2695-2745 | `catalog.bootstrap.StormCatalogSource` (complete-year bootstrap), the `uncertainty` estimators, `postprocess` | different method: RainyDay's spread is Monte Carlo variability between realizations; Stochastics separates sampling error (standard errors) from knowledge uncertainty (catalog-year resampling) |
| `RETURNLEVELS`, `RETURNTHRESHOLD` | driver lines 605-608, 708-731 | the analyzer's return-period grid; the post-processor's level grids | equivalent function |
| `SCENARIOS`, `NPERYEAR`, `PADSCENARIOS` (write realization NetCDF files: `writerealization`, `writerealization_nperyear`, `writemaximized`, `writescenariofile`) | driver lines 520-556, 639-652 | recipes (`stochastics.recipe`) with the export writers (DSS, HEC-HMS grid and meteorologic files, `storms.csv`, STAC) | not supported: no RainyDay scenario NetCDF; transposed events leave Stochastics as recipes and exports |
| `DIAGNOSTICPLOTS` | driver lines 464-485 | `exports.thumbnails` (storm thumbnails only) | not supported (no diagnostic plot set) |
| `ARFANALYSIS` | driver lines 785-805 (commented out) | none | not applicable (disabled in RainyDay) |
| RainyDay input archive (daily `rainrate` NetCDF read by `readnetcdf`, `createfilelist`, `rainprop_setup`) | `RainyDay_functions.py:readnetcdf`, `createfilelist`, `rainprop_setup` | `exports.rainyday.export_rainyday_archive` | equivalent: the written archive is read back by RainyDay's own readers (`tests/exports/fixtures/rainyday/evidence.json`) |

## Evidence

| Comparison | Record | Result |
|---|---|---|
| The RainyDay input archive read by RainyDay's own readers at `90d88d0` and `1b6397a` | `tests/exports/test_rainyday.py`, `tests/exports/fixtures/rainyday/` | every value and stamp read back exactly |
| Placement draws against `numbakernel_fast`/`kernelloop` over the Duwamish valid placements | benchmark T5 (`docs/benchmarks/README.md`) | 95,670 of 100,000 draws identical; the routine's other 4,330 fall outside the valid set (a routine RainyDay's uniform transposition no longer calls at `90d88d0`) |
| Window scoring against `catalogFFT_irregular` and `catalogNumba_irregular` on one year of Duwamish | benchmark T2 | timings only; the two programs report maxima in different units, so no value comparison is recorded |

No storm list, depth or frequency curve of RainyDay's catalog builder has been compared with
Stochastics on the same data. Such a comparison would also show the documented differences above
(missing data, separation, cover rule, plotting position), so it would need a declared tolerance per
difference rather than a bitwise gate.

## References

- Nathan, R., Jordan, P., Scorah, M., Lang, S., Kuczera, G., Schaefer, M., and Weinmann, E. (2016).
  Estimating the exceedance probability of extreme rainfalls up to the probable maximum precipitation. *Journal of
  Hydrology*, 543, 706-720. doi:10.1016/j.jhydrol.2016.10.044.
