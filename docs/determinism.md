# Determinism and reduction order

Reproducibility is specific to the artifact, dependency build and comparison rule.
Stable streams and reduction order preserve deterministic results within the
documented environment; they do not guarantee that every floating-point result or
message is byte-identical across operating systems or dependency versions. This
page records reduction order, while the tests state the applicable comparison for each artifact.

## Comparison boundaries

| Artifact or operation | Required comparison and limit |
|---|---|
| Canonical integer streams, stored input bytes and checksums | Exact equality for the same seed/layout or bytes. A changed seed layout is a changed identity. |
| Serialized scientific fingerprints | Exact for identical canonical inputs. A numerically close upstream value is not a matching fingerprint. |
| Floating-point kernels and Numerics outputs | Use the tolerance the artifact's tests state; shared Numerics/CLR execution is not an independent numerical method. |
| Platform `libm` functions and derived values | Windows UCRT and Linux glibc can differ by ulps. Retain the documented artifact-specific rule, including `tests/blakely_pins.py`; no new blanket tolerance is implied. |
| PROJ-derived coordinates, areas and summaries | Record pyproj and PROJ builds. `tests/pins.py` identifies values pinned to PROJ 9.8.1; a skipped comparison on another build is an evidence gap. |
| Diagnostic messages, paths and exception text | Check the specified semantic/error contract. OS-specific wording or path separators need not be byte-identical unless the artifact contract explicitly requires it. |
| Windows/Linux acceptance | Execute and retain both platforms separately. A skipped mandatory test, missing dependency or green aggregate CI status does not satisfy that platform's gate. |

For a portable product, record source/dependency identities, original inputs,
selected tests, counts, skips and the comparison rule with its output. Preserve
failed comparisons rather than regenerating pins or relaxing tolerances.

## Rules

1. **No BLAS in kernels.** Matrix products pick their blocking and summation order from the
   installed BLAS and the CPU, so two machines can disagree in the last bits. Kernels use
   gathers and explicit reductions instead.
2. **Reductions follow a declared order.** A sum is either sequential in a declared loop order
   (`np.cumsum(...)[-1]`, or a Python loop) or NumPy's pairwise `ndarray.sum()`, which is deterministic for a
   given array shape and layout. Each scalar below names which.
3. **Sorts are stable on `(value, tiebreak)`.** Ties are broken by an explicit index, never by
   the sort algorithm, except where a documented tie order (the .NET introsort replay) is the declared rule.

4. **Threads never change a bit.** Compiled kernels spread only independent rows (placements,
   columns, storms) over threads and run every reduction inside one thread, so their results do
   not depend on the thread count. Each parallel kernel holds one process-wide lock while it runs
   (`stochastics._kernels.PARALLEL_LOCK`): numba's `workqueue` threading layer, its fallback
   where neither OpenMP nor TBB is available, aborts the process when two Python threads enter
   parallel regions at once, so concurrent callers take turns instead. The archive kernels that
   run inside the scans' year-worker threads are serial, and the scans share FFT batches between
   free cores in contiguous spans of independent fields.

Floating-point basic operations (`+ - * /`, `sqrt`, comparisons, `floor`) are IEEE-754
correctly rounded on every supported platform. Transcendental functions come from the platform
`libm`; agreement must be checked under the artifact's own comparison (see the
lens row), not inferred for untested inputs. The numerical primitives are RMC.Numerics itself
(loaded through `pynumerics`), so the transcendental functions they call run in the .NET runtime, which
takes them from the same platform C library (the UCRT on Windows, glibc on Linux): they carry that library's
cross-platform ulp band. The Python-side ports call `math` (the same C library) through
the .NET `Math` edge conventions of `stochastics._dotnet.netmath`, and the compiled kernels keep their behaviour.

### Solvers, quadrature and special functions

Root finding, scalar and simplex minimization, quadrature and the special functions are RMC.Numerics calls, so
their results follow the Numerics assembly, not the installed SciPy:

| Operation | Numerics primitive | Where |
|---|---|---|
| Root in a bracket | `Brent.Solve` at its smallest relative tolerance | arrival-law inversions and profile-likelihood limits (`stochastics.transposition.arrivals`) |
| Bounded scalar minimum | `BrentSearch`, step tolerance `sqrt(2.2e-16) abs(x) + tolerance / 3`, at most 500 evaluations | negative-binomial shape and coupled-rate profiles (`stochastics.transposition.arrivals`) |
| Integral over [0, 1] | `AdaptiveGaussKronrod` with the QAGS strategy, absolute tolerance 0, at most 400 subintervals | marginalized arrival expectations (`stochastics.transposition.arrivals`) |
| Simplex minimum | `NelderMead` within bounds | the binned GPD fit (`stochastics.transposition.threshold`) |
| Bounded least squares in one scale | the coefficients in closed form at each scale, the scale by `BrentSearch` | the areal-reduction and correlation-length fits of the study steps (`separable_least_squares`) |
| `log Gamma` | `Gamma.LogGamma` | count-law log masses |
| Standard normal quantile | `Normal.StandardZ` | the normal scores of the study's areal-reduction steps (`stochastics.study.sst_steps`) |

In the archive, catalog, transposition, recipe, post-processing, study and region packages SciPy remains only where
Numerics has no counterpart: the real FFTs (`scipy.fft`: the placement scans and the
study's correlation steps), the image operations (`scipy.ndimage`: distance transforms, dilation, labels, running
maxima and the median and Gaussian filters), `scipy.special.xlogy` and `xlog1py`, and in `stochastics.domain.grow` the
sparse matrices and shortest paths of its growth order (`scipy.sparse`, `scipy.sparse.csgraph.dijkstra`) and the
nearest-neighbour searches of its smoothing (`scipy.spatial.cKDTree`). The region package's statistics (L-moments,
the kappa and GEV fits, the simulated regions, the normal scores and the gamma function) are Numerics calls. The archive scans record the NumPy
and SciPy versions they ran with, because the FFT surfaces depend on them.

Rule 1 covers the kernels: the functions that produce catalog, transposition, recipe and frequency-curve
values. The study steps (`stochastics.study`) are report computations on top of those values; they use NumPy's
matrix products, `numpy.quantile` and `numpy.interp`, and their pinned values carry tolerances, not bit
equality.

## Geometry

| Scalar | Reduction |
|---|---|
| `Ring.signed_area` | Sequential shoelace, `0.5 * sum(x[i] y[j] - x[j] y[i])` in vertex order |
| `Polygon.area` | Sequential over rings in stored order |
| `rasterize`: clipped area of one cell | Sequential over rings in stored order; each ring's clipped shoelace sequential, in coordinates local to the cell (vertices shifted by the cell's lower-left corner), so an interior cell weighs exactly 1 |
| `rasterize`: `CellWeightMask.total_area` | Sequential over covered cells in row-major order |
| `CellWeightMask.restrict(...).total_area` | NumPy pairwise `kept.sum()` times the cell area |
| `FractionalKernel.weight_sum` | NumPy pairwise `weights.sum()` |
| `valid_placements` | No reduction: elementwise `not (w > d + tolerance)` over slice windows |
| `circle_intersection_area` | Dimensionless chord geometry, `atan2`, `sqrt`, stable small-angle segment series; final radius multiplication in declared order |

## Catalog

| Scalar | Reduction |
|---|---|
| `StormCatalog.exposure_sum` | Sequential over storms in catalog order, `total += 1 / exposure_years` |
| `StormCatalog.arrival_rate` (record count) | One division, `m / record_years` (IEEE: a zero record length gives an infinity) |
| `StormCatalog.rate_coherence_delta` | `abs(rate - exposure_sum) / rate`; NaN unless the rate is positive finite |
| `StormCatalog.truncate_to_top`: declared rate | `rate * share`; the share is `kept / m` for uniform exposure or a full-width truncation, else the kept exposure rates summed sequentially in catalog order over `exposure_sum` |
| `StormCatalog.truncate_to_top`: selection | Sort on `(depth descending, index)`, NaN depths last, negative zero equal to zero |
| `StormCatalog.validate`: dense-grid mass | Sequential over cells in row-major order |
| `StormCatalogStratification`: order | Sort on `(depth, index)` ascending, NaN depths first, negative zero equal to zero (`depth_rank_order`) |
| `StormCatalogStratification.stratum_masses` | Per stratum `mass += 1 / Y_i` over its storms in depth-rank order, `/ exposure_sum`; the last stratum is `1 - sum` of the others in stratum order. Multiset form: `m_i / Y_i` in rank order over the multiplicity-weighted total summed in catalog order |
| `StormCatalogSource`: draws | One `MersenneTwister(seed)`; per realization, per observation year, `next_int(|years|)` over the observation years (empty years included) |
| `StormCatalogSource.rate_scale` | `sum(m_i / Y_i)` over positive multiplicities in catalog order, `/ exposure_sum`; 0 for a replicate that drew no storm-bearing year |
| `PoissonRateSource`: draws | `distribution.ppf(next_double())` per realization from one `MersenneTwister(seed)` |
| content and rainfall fingerprints | SHA-256 of the canonical little-endian stream (`identity.CanonicalStream`), fields in the order of contracts section 9.3 |
| `data_validity_fingerprint` | SHA-256 of one 0/1 byte per cell, row-major |
| `CatalogReader.display_summary`: available-data incremental mean | Sequential float64 sum from zero over finite supported native cells in bottom-row-major order, then divide by the contributing count; each bounded `np.cumsum` starts with the preceding chunk sum added to its first value |
| `CatalogReader.display_summary`, `pixels`: cumulative depths | Per cell, float64 zero plus each native float32 increment sequentially in interval order, including the requested final interval |
| `fit_seasonal_selection_weights` (`stochastics.catalog.seasonal`) | Every inner product (the target and tilted moments, the tilt exponents, the Hessian, the line-search slope, the returned weights' exponents) a sequential sum over the index from 0.0 in a compiled loop (`weighted_cell_sums`), never a BLAS matrix product; the minimum-norm Newton step solved by the RMC.Numerics singular value decomposition (`pynumerics.linalg.SingularValueDecomposition`), singular values below 1e-13 of the largest dropped |

## Transposition

| Scalar | Reduction |
|---|---|
| `ResponseKernels.prepare`: `watershed_weight_sum`, `sub_basin_weight_sums` | Sequential over mask cells in mask order |
| `ResponseKernels.prepare`: `watershed_weighted` | Elementwise `weight * climatology[cell]` |
| `ResponseKernels.collapsed_field` | Sequential over steps in time order, per cell (`field = block[0] + 0.0; field += block[t]`) |
| `ResponseKernels.basin_average_depth`, `enumerate_basin_average_depths`, `basin_average_depths_at` | Products `weighted[i] * collapsed[local_i]` in watershed-cell order, summed sequentially from `0.0` in a compiled loop, then `multiplier * sum / weight_sum` left to right |
| `ResponseKernels.write_basin_average_hyetograph` | Per step, products in watershed-cell order summed by `numpy.cumsum`, then `/ weight_sum` |
| `ResponseKernels.write_transposed_hyetograph` | Per step, products in sub-basin-cell order summed by `numpy.cumsum`, then `* (multiplier / sub_basin_weight_sum)` |
| `TranspositionEnumeration`: segments | Stable sort on `(depth, placement)`, NaN first |
| `TranspositionEnumeration`: best pairs | Strictly-greater scan in placement order before sorting (first attainer) |
| `TranspositionEnumeration.min_depth`, `max_depth` | `Math.Min`/`Math.Max` over the segment ends in storm order (NaN propagates) |
| `TranspositionEnumeration.exceedance_mass` | `mass += rate_j * (count_j / size_j)` sequential in storm order, then `/ exposure_sum` |
| `TranspositionDepthTable.nominal_probabilities` | `max` of `1 / Y_j` then `total += (1 / Y_j) / max` sequential in storm order; `((1 / Y_j) / max) / total / |V_j|` per pair |
| `TranspositionDepthTable.survival` | Kahan-compensated sum of the selected pairs' masses in table order, clamped to [0, 1] |
| `TranspositionDepthTable.create`: peak-duration depths | Per placement, each step's sum over watershed cells in mask order from `0.0` (cells outer, steps inner, one accumulator per step), `/ weight_sum`, then `find_peak`; placements spread over threads |
| `TranspositionDepthTable.context_fingerprint`, `metric_fingerprint` | SHA-256 of the UTF-8 prefix, the duration, the counts, the watershed cells and weights, and the placement sets (little-endian int64 and double) |
| `find_peak` | The literal rolling sums of the three branches (`sum += depths[start + whole - 1] - depths[start - 1]` and the fractional candidates) |
| `rank_historic_storms` | Strictly-greater scan over `enumerate_basin_average_depths` (earliest placement on ties); sort on `(depth descending, storm index)` |
| `prepared.binding_fingerprint` | SHA-256 of the canonical stream of contracts section 23.3 |
| `selection.build_selection_table` | Per member `w = (1 or m_j) / Y_j` (`* r_j` with ratios); `max` folded from 0, NaN-propagating; `numpy.cumsum(w / max)` (sequential) |
| `selection.search_cumulative`, `sample_placement` | Binary search for the first entry strictly above `u * total` (the last index otherwise); `placements[min(int(u * n), n - 1)]` |
| `UniformTranspositionDesign.fill_realization_state`: masses | Per stratum `m_i / Y_i` over the rank-ordered members, `/` the index-order multiplicity-weighted total; the last stratum (or the last one with mass) is `1 - sum` of the others in stratum order |
| `EnumeratedDepthStratification`: targets, boundaries | `math.exp(math.log(deep) + (math.log(shallow) - math.log(deep)) * fraction)` for the interior targets; bisection `mid = lo + 0.5 * (hi - lo)` on `exceedance_mass`, snapped by `smallest_depth_at_or_above` |
| `EnumeratedDepthStratification.stratum_masses` | For strata 1 to K - 1, `mass += (1 / Y_j) * (n_{j,s} / |V_j|)` over members in catalog order, `/ exposure_sum`; stratum 0 is `1 - sum` of the others in stratum order |
| `EnumeratedDepthStratification.fingerprint` | SHA-256 of the `STRATIFICATION_SALT` (a fixed hash constant, contracts Section 0.1) little-endian stream: version, K, the two targets, the boundaries, the masses, the pair counts |
| `EnumeratedDepthDesign.fill_realization_state`: masses | For strata 1 to K - 1, `(m_j / Y_j) * r_j` over members in catalog order, `/` the index-order total; stratum 0 (or the first stratum with mass) is `1 - sum` of the others in stratum order |
| `MagnitudeStratification`: draws and weights | Element by element in event order; the importance-weighted batch sums its densities sequentially, then scales each weight by `bin_weight / sum` |
| `StormTranspositionAnalyzer.run`: the per-storm read | `MersenneTwister(derive_seed(seed, "Storms"))` and `"Placements"`; strata in order, events in order, one storm draw (`Multinomial.CategoricalIndices` on the stratum's selection table, the first entry strictly above the scaled uniform) then one placement draw; depths per event through `basin_average_depth` or the storm's bulk gather (bit-identical); the assembler takes each event at `mass_s / E_s` in that order, the stratum weight sums, square sums and maxima sequential in event order |
| `StormTranspositionAnalyzer.run`: the AEP grid and the annualization | `math.exp(log(min) + step * i)` with the ends snapped; the per-storm exceedance `-log1p(-aep) / rate` (`Tools.Log1p`) capped at `Math.BitDecrement(1)`; the standard error `rate * exp(-rate * p) * se` |
| `StormTranspositionAnalyzer.run`: the annual-maximum read | `MersenneTwister(derive_seed(seed, "AnnualHitCounts"))`, `"AnnualStorms"`, `"AnnualPlacements"`; every year's count first by `min{k : F(k) >= u}` on the Poisson CDF table (`Gamma.UpperIncomplete(k + 1, rate)`, monotone, extended to 1; `Multinomial.CategoricalIndices` with `inclusive`), then a storm (`CategoricalIndices` on the exposure table) and a placement draw per hit in year order; the year maximum `Math.Max` over its hits from 0; the record sorted |
| `StormTranspositionAnalyzer.run`: the AMS quantiles, the flat-tail onset | Weibull positions `r / (Y + 1)`, linear in AS241 Z between adjacent maxima; slopes `(log d_i - log d_{i+1}) / (z_i - z_{i+1})` scanned from the deep end |
| `StormTranspositionAnalyzer.prepare_sweep` | Per storm: the point depth as the first cell attaining the largest collapsed total (strictly greater from 0); the best pair as the first placement attaining the largest depth of the bulk gather (strictly greater from -inf); the favorable depths sorted; `alpha(z)` as `sum += (n - lower_bound) / n` over qualifying storms in catalog order, `/ count`; `C_geom` and `D_max` strictly-greater scans in storm order |
| `TotalProbabilityAssembler` | Per-bin totals in event order; bin-local suffix sums from the largest value down, then the global suffix sums; the sorts replay .NET's introsort on tied keys (`sort_pairs`); the merged-tie positions `min(cumulative, 1 - 1e-16)`; the levels through Numerics' `Linear` in AS241 Z, one `Interpolate(IList)` call |
| `ArrivalRateCalibrator.calibrate` | The observed rate `-log1p(-1 / T)` (`Tools.Log1p`); severities from `TranspositionDepthTable.survival` (Kahan) or the hit count over `M`; the median of the feasible rates; the exact residuals by a stable sort of the pairs by depth and a sequential cumulative sum; the Monte Carlo verification through the analyzer clone (whole block) or its own Poisson loop (a duration), quantiles linear in probability |
| `ArrivalRateCalibrator.create_context_fingerprint` | SHA-256 of the UTF-8 `CalibrationContext` XML text with every number as `G17` |
| `CeilingPredictors` | Closed forms; `double.ExpM1` and `double.LogP1` as `exp(x) - 1` and `log(1 + x)` |
| `RainfallEventParent`: quantiles, survival | `threshold + scale * Tools.Expm1(shape * -log s) / shape` (`threshold + scale * -log s` at shape 0); the survival `exp(-Tools.Log1p(shape * (x - threshold) / scale) / shape)`; a generic annual law calls its Numerics `InverseCDF` at `exp(-lambda s)`; one value at a time through `math` and `Tools.Expm1`/`Log1p` |
| `resolve_arrival_rate` | `rate += m_j / Y_j` sequential in storm order (record-count catalogs only) |
| `SstEventSampler`: band masses and tables | Pair weights `p_i * (m_j / max m)`; Kahan sums of the eligible weights; eligible pairs stably sorted on `(depth, pair)`, NaN first; tie groups fill the bands in that order by the Kahan running mass over the eligible mass; each table is the Kahan running sum over its Kahan total, exactly 1 from the last positive weight on, its probabilities the table's differences |
| `SstEventSampler`: draws | Per row: the first table entry strictly above the uniform (a binary search, vectorized over rows by `_select_many`), the placement `pairs[min(int(u * n), n - 1)]`, the survival `(1 - upper) + nominal * (1 - u)`, the parent quantile one row at a time |
| `SstEventSampler.context_fingerprint` | SHA-256 of the .NET `BinaryWriter` stream: `sst-iid-aligned-v1`, the table's context fingerprint, the units, the parent's unformatted `XElement` text (or `plain`), the rate, the cutoff when nonzero, the ends with the band masses and proposals, the multiplicities |
| `SstParentSampler`: conditional proposals | Targets `p_i * (m_j / max m)` summed sequentially (LINQ `Sum`); tilts `exponent * log(depth)`, `exp(log - max)`; the proposal table through `Cumulative` |
| `SstStormScaler`, `write_scaled` | The kernels' series at multiplier 1, then `value * factor` per step |
| Not-applicable sampler values | .NET's `double.NaN`, the negative quiet NaN `0xFFF8000000000000` (`sampling._text.DOTNET_NAN`), so saved product arrays carry those bits |

## Date-index chains

`stochastics.chains` emits integer record indices, so its outputs are bitwise reproducible on every
platform wherever the draw resolution and the neighbour ranking are; the only floating-point
values are the kNN distances and the kernel table.

| Scalar | Reduction or order |
|---|---|
| Season keys | Integer calendar arithmetic on the naive ticks: the month, or the 2001 day of year of `(month, min(day, d_max))` (29 February maps to 28 February); circular key distance on 12 or 365 |
| Pools | Ascending record indices; a step enters when its season distance is within the window and its run of consecutive valid steps is at least the method's minimum (`L_b` for a block start, 2 for a kNN state, 1 for a stationary start) |
| Draw order | Block: one draw per block start in output order. kNN: the first state, then one draw per step. Stationary: the first start, then per step the restart uniform followed by the start pick, both always consumed. Variant: one draw per block start in record order |
| Draw resolution | Uniform arrays: `min(floor(u * n), n - 1)`. Mersenne Twister: `Next(n)` rejection on the raw 32-bit stream and `NextDouble = raw * 2**-32`, resolved in slot order from blocks of raw outputs no longer than the slots still owed |
| kNN coefficients | `omega_m / sigma_m**2` per season key and feature, `sigma_m` the sample standard deviation over the key's kNN pool by `Numerics.Data.Statistics.StandardDeviation`; zero for a constant or single-step pool |
| kNN distances | `sum_m c_m (x_jm - x_im)**2`, sequential over features in feature order from a zero accumulator; neighbours ranked by `(distance, record index)` through an insertion top list over the pool in ascending index order (the squared distance ranks, so two squares rounding to one root stay ordered) |
| Kernel table | Lall-Sharma: `1/r` summed sequentially over `r = 1..k_n`, each cumulative entry divided by the total (the last entry is exactly 1); uniform: `r / k_n`. Rank = first entry strictly above the uniform (binary search), clamped to the last rank |
| Neighbour count | `max(1, floor(0.5 + sqrt(n)))` over the pool size `n`, IEEE `sqrt` |
| Shared ties (the default) | The group's bounds in the table, `floor((u - c_lower) / (c_upper - c_lower) * members)`, clamped; members in ascending record index |
| Batches | Each chain's loop runs whole inside one thread; `prange` spreads chains only |

## Archive basin scans

The AORC basin scans (`stochastics.gridded`) reduce the decoded hourly cells to basin series and window totals
through two compiled serial kernels (`stochastics._kernels.gridded`), never `einsum`, `np.convolve` or prefix
differences, so the totals do not depend on the BLAS build, the vector width or the record length.

| Scalar | Reduction |
|---|---|
| Basin scan: hourly basin means | Per hour, `sum_j values[j] * weights[j]` over the basin's cells in cell order from 0.0 (`weighted_cell_sums`) |
| Basin scan: window totals | Each window `series[s] + ... + series[s + D - 1]` summed afresh, left to right in time from 0.0 (`window_sums`), then the decode convention's one conversion to millimetres |
| Storm templates: basin and sub-basin means | Per hour, every weight vector (the basin, then each sub-basin in declared order) summed over the cells in cell order from 0.0 in one `weighted_cell_sums` call |
| Catalog diagnostics: window and basin sums | Per cell, each window summed afresh in time order (`window_sums`); then per window the cells weighted in cell order from 0.0 (`weighted_cell_sums`) |
| `legacy-float32` window read-out | `(int64(count_sums) * 13421773 + residual_sums) * 2**-27`: exact below 2**53 (any window up to 20,000 hours); beyond, the int64 total is exact and rounds once on the conversion to binary64 |

The FFT placement surfaces are not reduced this way: they carry round-off of the order of the field's largest value
times the machine epsilon, so a placement over dry cells can score a tiny nonzero mean (negative included, about
`-1e-15` mm). The surfaces are not clamped; read the direct weighted sums for a sign or zero test.

## Record readers

`stochastics.records` and the hourly basin series hold values a chain gathers; their reductions are
sequential, preserving the declared operation order. Byte equality also requires identical input values,
conversion constants and qualified runtime behavior; the per-artifact rules above govern cross-platform acceptance.

| Scalar | Reduction or order |
|---|---|
| Basin series: weighted means | Per hour and weight vector, `sum_j values[j] * weights[j]` over the basin's sparse cell order from 0.0 in a compiled loop; then one multiplication by the scale (temperature) or the decode convention's single conversion (precipitation) |
| `RecordSeries.aggregate` | Per block, the member steps added in time order from 0.0; a mean divides that sum by the member count |
| `RecordSeries.with_antecedent_total` | The `steps` preceding values added in time order from 0.0 |
| `read_nwis_instantaneous` | Readings sorted by UTC time (stable), summed per step by `numpy.bincount` (a sequential pass in that order), divided by the count |
| Unit conversions | One multiplication or division per value (`25.4`, `0.3048`, `0.3048**3`); temperature `C * 1.8 + 32` and `(F - 32) / 1.8`; kelvin less `273.15` |
| `RecordSeries.fingerprint` | SHA-256 of canonical JSON (step, basis, identity, names, units, columns, shapes), the little-endian calendar, then per series the validity bytes and the little-endian values with every NaN written as `0x7FF8000000000000` |

## Rainfall uncertainty

| Scalar | Reduction |
|---|---|
| `ExactRainfallMeasure` tails | The pairs sorted by depth in the order .NET's `Array.Sort(keys, items)` leaves ties (the stable sort when every tie group carries equal masses, else the introsort replay of `transposition.assembler.sort_pairs`); from the deepest pair down, `AddCompensated` (Kahan) of the masses, the strict tail before an atom's own masses and the inclusive after, each clamped to [0, 1] |
| Annual tails and quantiles | `transposition.rate.annual_exceedance_probability(rate, S)` (`Tools.Expm1` below intensity 1e-4); inverses by binary search on the atoms, no interpolation |
| Contribution rows | `mass * ((count - LowerBound) / count)` per storm; year rows by `AddCompensated` in storm order |
| Bootstrap rows | Per replicate, `AddCompensated` of `m_y * row_y` over the complete years in chronological order, numerator over the resampled exposure, clamped |
| Reweighted measures | The depth-sorted pairs (the .NET tie order where the masses differ within a tie group), `(m_y / N*) / M_j` per selected pair |
| Jackknife intervals | `AddCompensated` of `log(x_j) / m`, then of the squared log deviations; `sqrt((n - d) / (d m) * ss)`; running maxima in grid order; `math.log` / `math.exp` per value |
| Smaller-sample laws | Integer qualification counts per (year, placement denominator), `AddCompensated` of `count / denominator` over ascending denominators; centered numerators `n K_m - m K_n` exact in integers before conversion |
| Exposure rows | Per storm the strict exceedance share, `AddCompensated` of the shares and of their squares in storm order |
| Two-L-moment parent fit | `Statistics.LinearMoments` of the excesses (sequential probability-weighted moments); the mean annual CDF by `AddCompensated` of `F_r / B` in refit order |
| Fingerprints | SHA-256 of the .NET `BinaryWriter` stream of each class (`_dotnet.BinaryHash`) |
| Not-applicable values | .NET's `double.NaN` (`0xFFF8000000000000`), so saved rainfall products carry those bits |

Later sections (frequency) are added as their kernels land.

## Frequency-curve post-processor

| Scalar | Reduction |
|---|---|
| `survival.prepare`: event order | Routed and missing events in ascending `event_index` within a realization (the order the drivers add them); the skip-mass channel summed sequentially in that order, the sampled draws per bin likewise |
| `survival.prepare`: layout | Per-bin masses sequential in event order; values sorted with `.NET`'s introsort replayed when a span holds ties (`sort_pairs`), else NumPy; suffix sums from the largest value down, bin-local first, then global |
| `survival` support points | Merged tie groups from the largest value down, `cumulative += tie weight` (the group summed first), each position clamped to `1 - 1e-16` |
| `survival.levels_at` | `OrderedPairedData.GetXFromY(a)` over (levels descending, positions ascending) in Z space: the same three operations from the same segment end point as Numerics' `Linear` over (positions, levels); the atom's floor above its threshold |
| `survival.tail_effective_sample_size` | NumPy reversed `cumsum` of `w / max(w)` and of its squares |
| `grids.level_grid_driver`, `level_grid_scoped` | `Stratify.XValues` midpoints (RMC.Numerics); the scoped pad `0.25 (max - min)` or `(max/min)^0.25` |
| `grids.aep_grid_driver` | `z_i = z_min + (z_max - z_min) i / (n - 1)` sequentially, `1 - Normal(0, 1).CDF(z)` through RMC.Numerics, ends pinned; with `min_aep` below 1e-16, `z_max = -InverseCDF(min_aep)` and the nodes above the median are `CDF(-z)` |
| `grids.annual_grid_sst` | `exp(log(min) + step i)` with `math` (the platform C library, as .NET `Math`), ends pinned |
| `grids.per_storm_grid` | `-Tools.Log1p(-AEP) / lambda`, capped at the largest double below 1 |
| `measures.annualize` | `-Tools.Expm1(-lambda s)` below intensity 1e-4, `-(exp(-lambda s) - 1)` above, `s` clamped at 1 |
| `measures.AnnualMaximum`, naive | Survival kernel at weights `1/n` in one stratum; the level read is `EmpiricalDistribution(sample, PlottingPostionType)` at `1 - AEP` (RMC.Numerics) |
| `measures.AnnualMaximum`, importance sampling | AEP at a level is `sampling.annual.estimate_exceedance` (NumPy `mean`/`std`/`sum`; the self-normalized estimate from the relative weights `exp(log W - max log W)`, and `sampling.annual.self_normalized_exceedance` when the ordinary weights `exp(log W)` overflow or all underflow, which the ordinary estimator refuses); positions `np.cumsum` of `w / max(w)`; the level read through `OrderedPairedData.GetXFromY(AEP)` on (maxima ascending, `1 - F` descending) |
| `assemble`: year maxima | Each year's maximum starts at `-inf`; `np.maximum.at` over the events assembly takes (every channel but none) and `np.add.at` of their log weights, in `event_index` order; a non-routed event enters at `-inf`, so a year without a routed event keeps `-inf` and exceeds no level, its level read at `min(0, smallest routed maximum)` (`table.year_maxima`) |
| `measures.PoissonEvents` | AEP at a level is `sampling.annual.estimate_exceedance`; the level read is the survival kernel over the years at `exp(log W) / N` (ordinary) or at the relative weights `exp(log W - max log W)` over their NumPy sum (self-normalized, scale-free: a constant added to every log weight changes no bit) in one stratum, read through `OrderedPairedData` |
| `measures.EnumeratedPairs` | `ExactRainfallMeasure` over the pairs sorted as `.NET`'s `Array.Sort` leaves ties; tails by compensated (Kahan) addition from the deepest pair down; the level read is the binary-search generalized inverse |
| `uncertainty.ensemble.summarize_curves`: means | `Statistics.Mean` (RMC.Numerics: sequential `sum += x; sum / n`) over each node's finite members in realization order |
| `uncertainty.ensemble.summarize_curves`: bands | `Statistics.Percentile` Type 7 over each node's finite members (unsorted input, Numerics sorts); weighted: the weighted `Statistics.Percentile` over members sorted by (level, realization) |
| `uncertainty.ensemble.expected_curve` | `UncertaintyAnalysisResults.ProcessMeanCurve` (64 fixed reduction chunks, thread-count invariant) over the members' survival distributions at `1 - AEP` |
| `assemble.predictive_mixture` | Groups of equal `ku_group` in order of first appearance; the annual AEPs summed `+= (W_g / W) A_g` sequentially in that order |
| `results` 1.2 summaries | NumPy sequential `total[finite] += curve[finite]` per realization, divided by the finite count; RMC.Numerics `Statistics.Percentile` (type 7) per node over its finite members, all nodes in one `Statistics.ColumnPercentiles` call |
| `uncertainty.bootstrap.draw_years` | One `MersenneTwister(seed)` stream (the NumPy twin), `Next(n)` per draw in replicate-then-year order |
| `uncertainty.bootstrap` replicate reads | Event images `m_e w_e` normalized by their NumPy sum; the exact atom measure over them (compensated tails); year maxima as `assemble` takes them (from `-inf`, negative values kept, a year without a routed event at the floor `min(0, smallest routed maximum)` and below every level; maxima read on the atom axis shifted by that floor), year log weights by `np.add.at` in event order; Poisson-events marks `log w_e + log m_e - log E_f[m]`, `E_f[m] = sum_s f_s m_(y(s)) / sum_s f_s` over every catalog storm in catalog order (`CatalogYears.storm_weights` f, uniform without them) |
| `uncertainty.bootstrap` bands | `Statistics.Percentile` Type 7 per node over every replicate; the replicate means by `Statistics.Mean`; enforcement as the jackknife's (running maxima common to rare, then the ceiling) |
| `uncertainty.beta.beta_limits_at_erl` | `annual_beta_quantiles`: `BetaDistribution.InverseCDF` (RMC.Numerics) of `Beta((n + 1)(1 - p), (n + 1) p)`, one distribution per element; limits by the curve's own annual read at `1 - u` |
| `uncertainty.jackknife` | Deletion states read as the bootstrap's replicates (multiplicities 0/1, `n - d` years); the frozen algebra of `RainfallJackknifeIntervals` (compensated sums of logs, running maxima, the cap); the influence mean by `AddCompensated` of `x_j / n` |
| `postprocess.results` fingerprints | SHA-256 of little-endian bytes: the level grids then the AEP grid; the event table's columns in a fixed order then the target ids |

## Fragility curves

| Quantity | Reduction |
|---|---|
| `fragility.combine_modes`, `downscale`: probability at a load | Each tabulated mode through RMC.Numerics `Linear` at the load (zero below its first load); De Morgan and downscaling as `0 - expm1(sum_k log1p(-F_k) / K)`, the log survivals added in the modes' order from zero; a direct sum adds the modes in that order |
| `ResponseCurve.inverse` of a composition | The knot by a left `searchsorted` on the knot probabilities (on the knot survivals for a segment curve's upper half, inside a downscaled curve). Inside a segment: De Morgan over tables by the compiled Newton iteration of `stochastics._kernels.fragility` from the segment's start (`F <- F + p_k S`, `S <- S (1 - p_k)` in the modes' order, at most 12 steps, then bisection for a deviate that still moves); a direct sum in closed form; a downscaled curve through its segment curve at `-expm1(K log1p(-u))`; any other nesting by bisection on the probability |
