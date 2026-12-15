# stochastics.frequency

The precipitation-frequency subpackage has two parts.

**The frequency kernels** run on RMC.Numerics (through `pynumerics`): the GEV fit to published quantiles,
the parameter-set sampler, the Atlas 14 width-matching record-length solve, the ensemble summaries
and the expected curve, the tabulated curves, the frequency-curve hazard, the NUREG/CR-7271
areal-reduction table and the critical-duration rule. Each function follows a declared
operation order; the Numerics work (quantiles, covariances, the multivariate normal, Brent, the
ensemble summaries through `UncertaintyAnalysisResults`, the parametric bootstrap through `BootstrapAnalysis`)
is Numerics' own, and the remaining transcendental calls go through Python's `math` module with the .NET
`Math` edge conventions, so the results are bit for bit the same on one platform.

**The data plane** runs on the kernels: Atlas 14 point
acquisition with the published 90 percent bounds, exact mask-weighted areal averaging (through the
pure rasterizer, `geometry.rasterize`), the depth-duration-frequency table artifact, the Atlas 14
curve built from a boundary with its provenance record, the view documents, HUC-2 detection, the
facades over the critical-duration and AEP-range rules, and the empirical basin-ARF assessment
(`arf`, documented with the basin forcing). `tests/frequency/fixtures/data_plane_pins.json` pins every record and view document it writes. Notes:

- the curve model is written as its `stochastics.frequency.curve` 1.0 JSON record, `frequency-curve.json`;
- the record's `engine` section, and the `package_version` and `package_sha256` the dictionary
  adapters attach, name the implementation: the package version and the SHA-256 of the
  `stochastics.frequency` sources, and the RMC.Numerics release and the SHA-256 of the loaded `Numerics.dll`;
- the chart's confidence-band legend label reads `90% confidence interval · <years> yr record` (the
  curve's interval width and record length);
- the Atlas 14 sampling cells (`sampling_cells`) take each cell's clipped area in coordinates local to
  the cell, so a cell wholly inside the boundary weighs exactly 1 (`tests/frequency/fixtures/data_plane_pins.md`).

The whole package imports without the optional extras: pyarrow, pyproj and
shapely (the `frequency` extra) load when a table artifact, a projection or a region is first needed.

!!! note "One C runtime"
    The committed Blakely records were recorded on Windows. The cell weights' cosine is the C
    runtime's, and the UCRT misrounds 44 of the 153 Blakely latitudes by one ulp where glibc rounds
    every one correctly. The table therefore replays byte for byte on Windows and within 4 ulps under
    glibc. Every value downstream of the GEV quantile fit, an ill-conditioned least squares, then
    moves by about 1e-8 relative (`tests/blakely_pins.py`).

!!! note "Two different record lengths"
    `solve_equivalent_record_length` (in `record_length`, and the adapter of the same name
    in `curves`) is the **Atlas 14 width-matching solve**. It finds the record length whose GEV
    sampling uncertainty reproduces a published curve's 90 percent confidence width at an anchor
    AEP. That record length is an input to the expected-curve and frequency-curve estimates. It is
    **not** the catalog equivalent record length of a storm catalog, which
    this package never computes or reports.

The package-level names are the data plane's and the kernels' classes and functions (`__all__` lists
both). Three kernel functions share a name with a data-plane adapter that returns plain
dictionaries: `solve_equivalent_record_length`, `expected_curve` and `validate_aep_range`. The
package name refers to the adapter; the kernel version is reached through its module, for example
`stochastics.frequency.record_length.solve_equivalent_record_length`. The adapter
`curves.expected_curve` estimates a `FrequencyCurve` with the curve model's linked Latin-hypercube
sampler, as `atlas14_curve` does, where the kernel `expected.expected_curve` (the counterpart of
`PrecipitationFrequency.ExpectedCurve`) draws plain simple-random sets.

## Supplied precipitation definitions

`stochastics.frequency.supplied` constructs a `FrequencyCurve` from explicit source
values. `supplied_frequency_catalog()` is a static catalog of the families, ordered
parameters and uncertainty combinations the facade supports; it does not initialize
the .NET runtime. `build_supplied_frequency()` evaluates through shared Numerics.

A deterministic table requires at least two source rows with strictly decreasing
AEPs in `(0, 1)` and strictly increasing, finite, nonnegative depths. It becomes a
certain `EmpiricalDistribution` parent with no value transform, Normal-Z probability
interpolation, and no extrapolation. JSON records preserve the exact original AEPs,
depths, transforms and extrapolation. Clones and realizations retain the table.
Neither an ensemble nor driver-assigned percentiles are introduced.
The curve owns a copy of an empirical parent. Reads of `parent_distribution`,
`results` and an empirical realization return defensive copies; to change a table,
edit a copy and assign it to `parent_distribution`. This discards the old estimate
and initialized realizations before the new definition can be used.

`preview_supplied_frequency()` includes every source node and only library-ladder
nodes within the table's actual support. `coverage.complete` reports whether that
support spans AEP 0.9 through 1e-8; short tables are inspectable but cannot claim
coverage through endpoint holding. An explicitly supplied parametric distribution
is evaluated on the library ladder, without claiming observed-record support.
Nonfinite and negative precipitation values are refused.

The facade exposes certain and imported-ensemble forms of GEV, generalized Pareto,
Gumbel, Normal, LogNormal, LnNormal, Pearson III, log-Pearson III and four-parameter
kappa. LogNormal and log-Pearson III take base-10 logarithmic parameters; LnNormal
takes real-space moments. Estimated uncertainty currently exposes GEV's existing
linked and plain asymptotic-normal methods, each with Latin-hypercube or simple-random
draws, and explicit record length, count, seed and interval width. The existing
`ParameterEnsemble` retains imported rows, weights and their digest, and for LogNormal and log-Pearson III the
logarithm `base` the rows are in (10 when a record names none; see [Parameter ensembles](numerics.md#parameter-ensembles)). An uncertain
percentile table is a separate `TabularFrequencyCurve` representation and is not
accepted by this deterministic-table interface.

`unit_system` is `us` (inches) or `si` (millimetres); `basis` is `point` or `areal`
(basin average). Construction does not apply an areal-reduction factor.
`definition_sha256` is the curve's content hash: duration, units, basis, source
values and uncertainty settings contribute, while names and identifiers do not.
`SuppliedFrequencyValidationError` is a `ValueError` with `field` and `message`
attributes, so a consumer can report `definition.rows.1.depth` without parsing text.
Unsupported definition, source-row and uncertainty fields are rejected instead of
being silently omitted from the stored scientific definition.

```python
from stochastics.frequency.supplied import (
    build_supplied_frequency,
    preview_supplied_frequency,
)

curve = build_supplied_frequency(
    {
        "kind": "tabular",
        "rows": [
            {"aep": 0.9, "depth": 3.0},
            {"aep": 0.1, "depth": 8.0},
            {"aep": 1e-8, "depth": 20.0},
        ],
        "uncertainty": {"mode": "none"},
    },
    duration_hours=72.0,
    unit_system="us",
    basis="areal",
)
preview = preview_supplied_frequency(curve)
assert preview["coverage"]["complete"]
assert preview["mean_depths"] is None
```

::: stochastics.frequency.supplied

## GEV fits to quantiles

`fit_gev_to_quantiles` minimizes the sum of squared quantile errors (relative errors with
`relative=True`) over the full published table,
with location and scale profiled exactly at each trial shape. The shape search runs a coarse grid,
a `BrentSearch` polish at relative tolerance 1e-12, then compete-and-win among the polished shape,
the three-quantile ratio seed, the Gumbel shape and the grid best. A shape within 2e-5 of the
±10 bounds snaps to the bound and is flagged. `validate_aep_range` reports whether a table covers
the screening range (by default AEP 0.9 to 1e-8) and where GEV extrapolation begins.

::: stochastics.frequency.fit

## Parameter-set sampler

`sample_parameter_sets` draws from the parent's asymptotic normal in one of four cells:

- the plain method maps a unit draw `d` of `MultivariateNormal(0, Sigma(1))` (simple random or Latin
  hypercube) to `theta + d / sqrt(n)` (one unit draw serves every record length; drawing
  `MultivariateNormal(theta, Sigma(1) / n)` at each record length is equal in distribution but not
  bit for bit);
- the linked method (GEV only) works in link space: identity on location and shape, log on scale,
  with the link-space covariance made positive definite.

The standard-normal draws depend only on the seed and count. `ParameterSampler` draws them once and
maps them to any record length; this is the common-random-number property of the record-length
solve. Families with an asymptotic covariance are served: GEV, generalized Pareto, Gumbel, Normal,
LogNormal, LnNormal, Pearson III, log-Pearson III and Kappa-4.

::: stochastics.frequency.sampler

## Atlas 14 width-matching record length

The pool of draws is fixed at the minimum record length (10 years by default; Atlas 14 workflows
use 50), and Brent root finding runs in `ln n`. A root outside the policy bounds is reported at the
bound with a warning. One re-fix pass runs when the width over the draws valid at the solution
differs by more than 0.5 percent. The per-row diagnostics give the width each published row
implies at the solved length.

::: stochastics.frequency.record_length

## Ensemble summaries and the expected curve

`summarize_ensemble` is the counterpart of `UncertaintyAnalysisResults`: the parent's quantiles (mode),
type-7 percentile intervals, and the mean curve `E[F(x)]`. The mean curve is computed on a
log-spaced grid with the 64-chunk reduction, a strictly increasing knot filter, then interpolation
in the normal variate. `expected_curve` is the counterpart of `PrecipitationFrequency.ExpectedCurve`: the
posterior-predictive curve at a record length, its extrapolation gate, and the smooth GEV refit over
AEP 1e-7 to 0.5. The refit minimizes the relative residuals (`fit_gev_to_quantiles(..., relative=True)`,
each squared residual weighted by `1 / depth^2`), so the frequent end is matched as closely as the rare end; a
largest relative departure from the mean above `REFIT_DEVIATION_WARNING_THRESHOLD` (0.10) adds a warning.

::: stochastics.frequency.expected

## Tabulated curves

`EmpiricalDistribution` interpolates ascending (value, non-exceedance probability) nodes on normal
probability paper and holds the end nodes outside the table. `create_tabulated_curve` builds the
expected curve's simulation input, which is exact at every node. `TabularFrequencyCurve` serves
co-monotonic curve samples at driver-assigned percentiles.

::: stochastics.frequency.tabular

## The frequency-curve hazard

`FrequencyCurve` holds a parent and, when uncertain, a stored ensemble. The ensemble is either drawn
(`estimate`) or imported from a `ParameterEnsemble` (`estimate_ensemble`). An import with unequal
weights is resampled to equal weight with the curve's seed, and its rows and weights are digested
with `ensemble_digest`. A model is served exactly the summarized
ensemble (`stored_ensemble`, `initialize`, `get_realization`). `convert_to` changes the unit system
exactly for GEV, Gumbel and Normal parents. The bootstrap method refits `realizations` resamples of `round(effective_record_length)`
values drawn from the parent with Numerics' `BootstrapAnalysis` (`estimation_method`, seeded by `prng_seed`),
excludes the failed refits with a warning and summarizes the replicates; `tests/frequency/test_curve.py` pins the
bootstrap columns of a sampler study (`sampler_comparison.csv`) bit for bit on Windows.

The curve's file form is the `stochastics.frequency.curve` 1.0 JSON record
(`to_dict`, `to_json`, `from_dict`, `from_json`). The record holds:

- `contract` and `version`;
- the identity and display members: `id`, `name`, `description`;
- the hashed configuration: `variable`, `unit_system`, `duration_hours`, `depth_basis`,
  `parent` (family and parameters), `is_uncertain`, `method`, `draw_design`,
  `effective_record_length`, `estimation_method`, `realizations`, `prng_seed`,
  `confidence_interval_width`, `probability_ordinates`;
- `ensemble_imported`, `imported_ensemble` (a `stochastics.numerics.parameter-ensemble` 1.0
  record or null) and `ensemble_digest`;
- `results`: the mode and mean curves, the confidence intervals and the parameter sets, with NaN
  written as null;
- `estimation_warnings`.

`content_hash` is the SHA-256 of the canonical JSON of the hashed configuration and the imported
ensemble's digest (its rows and weights, not its `source` label), never of the display members or
the derived estimate. A LogNormal or log-Pearson III parent keeps its logarithm base through the
estimate, the realizations and the JSON record. `to_parquet` writes the estimate on the ordinates.

::: stochastics.frequency.curve

## Areal reduction (NUREG/CR-7271)

The table is read from `frequency/data/nureg_cr7271_arf.json`, a `stochastics.frequency.arf-table`
1.0 record derived from the verification CSV `nureg_cr7271_arf.csv`, and a test pins the two
together. Factors interpolate in `ln(area)` from the 10 square-mile point anchor; the duration curve
holds the 3-day value beyond 72 hours with a warning. This module is not `arf`, the empirical
basin-ARF assessment.

::: stochastics.frequency.arf_table

## Critical duration

::: stochastics.frequency.duration

## Enumerations

::: stochastics.frequency.enums

## Atlas 14 acquisition

Data source: NOAA Atlas 14, *Precipitation-Frequency Atlas of the United States*, Volumes 1-12 (Bonnin, G. M., et al., and
Perica, S., et al., 2004-2024), NOAA National Weather Service, Hydrometeorological Design Studies Center
(<https://www.weather.gov/owp/hdsc_currentpf>); the estimates are served by the Precipitation Frequency Data Server
(<https://hdsc.nws.noaa.gov/hdsc/pfds/index.html>). Cite the volume and version a study's points fall in; the cache
manifest records them per point.

::: stochastics.frequency.atlas14

## Areal averaging

::: stochastics.frequency.areal

## Table artifacts and the dictionary adapters

::: stochastics.frequency.curves

## The Atlas 14 curve

`atlas14_curve` fits the critical-duration row, solves the width-matching record length with the
curve model's sampler (never below 50 years), estimates the `FrequencyCurve`, tabulates the
anchor's 90 percent width at 40 record lengths from the estimate's own draws (one
`ParameterSampler` mapped to each length), and reads the NUREG/CR-7271 factors at the fitted
duration (`arf_table.estimate_factor`). Progress arrives after each 500-set block of the estimate;
a cancel read there stops the estimate before its next block.

::: stochastics.frequency.extraction

## The curve and its files

`to_files` writes the curve model as `frequency-curve.json` (its `stochastics.frequency.curve` 1.0
record, with the estimate and the stored parameter sets), the Atlas 14 record, the table and the
views; `from_files` reads them back and restores an estimated curve that draws the same views. A
directory holding a `frequency-curve.xml` instead is refused; `from_files` names the file in its error.

::: stochastics.frequency.curves_model

## View documents

::: stochastics.frequency.views

## HUC-2 detection

::: stochastics.frequency.huc2

## Facades

::: stochastics.frequency.facades

## The dam screening tool's Atlas 14 profile

`dst_atlas14_curve` is `atlas14_curve` at fixed settings, with a `dst_profile` section in its record
([Atlas 14 for dam screening](../technical-reference/atlas14-dam-screening.md)).

::: stochastics.frequency.dst

## Regional curves from GHCN-Daily gauges

`regional_curve` composes the GHCN-Daily readers and the regional screening into one call
([Regional precipitation frequency](../technical-reference/regional-precipitation-frequency.md)).

::: stochastics.frequency.ghcn_regional

## Standard design storms

`standard_storm` builds NOAA Atlas 14 temporal-distribution and NRCS design storms as pattern templates
([Standard design storms](../technical-reference/standard-design-storms.md)).

::: stochastics.frequency.design_storms
