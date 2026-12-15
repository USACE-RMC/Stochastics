# Fitted rainfall parent uncertainty

This product refits a fixed-threshold Poisson–GPD rainfall parent from original
storm observations grouped by complete observation year. It preserves the
coupling between the fitted storm magnitudes and occurrence count. The
threshold and basin hit probability are fixed, explicit inputs. The product is
conditional on its stated observation and parametric model assumptions and is
unqualified for rainfall uncertainty coverage.

Each input scalar belongs to one original catalog storm. Scalars follow catalog
storm order and carry their units, scientific magnitude definition and source
identity. Transposed placements, importance-sampling rows and simulated annual
maxima are not original observations. Repeated storms remain linked to their
original year. Only strict magnitude exceedances above the declared threshold
enter the fit; equal/below-threshold scalars remain in the input audit.

The observation history explicitly declares complete years, observed empty
years and unobserved gaps. Complete zero-event years contribute to exposure;
unobserved years do not become zeros. Partial histories or changing detection,
source or spatial support require a separate observation model. Independent
stationary years and a complete above-threshold Poisson–GPD observation law are
caller declarations with evidence. Gaps, crossing-year events and overlapping
storm windows require explicit support for their treatment.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.uncertainty import uq

# catalog/history retain original storm dates and explicit observation years.
# magnitudes contains one ORIGINAL observed scalar per catalog storm, in order.
assumptions = uq.make_rainfall_parent_assumptions(
    complete_above_threshold_observation=True,
    independent_stationary_years=True,
    poisson_gpd_observation_law=True,
    evidence="The declared complete iid Poisson–GPD observation design.",
)
parent = uq.prepare_rainfall_fitted_parent(
    catalog, history, magnitudes,
    threshold=25.0,
    source_identity="original-observed-storm-depths-v1",
    magnitude_definition="Original fixed-basin 72-hour storm depth",
    depth_units="mm", hit_probability=1.0, assumptions=assumptions,
    experimental=True,  # refused without it: coverage is unqualified
)
audit = uq.rainfall_fitted_parent_observations(parent)
source = uq.evaluate_rainfall_parent_refit(
    parent.SourceFit, [0.0, 25.0, 50.0, 100.0], aeps=[0.01, 0.001],
)
```

Already observed fixed-basin depths use `hit_probability=1.0`. A value below
one requires original domain scalar storm marks and separately justified
independent basin thinning. Thinning an already basin-observed occurrence
process a second time changes its estimand and is unsupported.

The declarations in this example require evidence from the user's observation
design. They are not defaults inferred from catalog dates or successful fits.
For justified gaps, crossing-year events or overlapping windows, pass the
corresponding boolean declaration and `support_justification` explicitly.
Validation retains its applicability conditions and refusal reasons.

The audit exports read-only `storm_index`, `storm_year`, `magnitude`, `selected`
and complete observed `years` arrays. It keeps equal/below-threshold input rows.
The parent `source_identity` must exactly match the source identity declared
for complete observation years in the history. Source identities are preserved
through preparation and refitting; they are not silently reconciled.
Metadata retains fixed threshold, hit probability, scientific scalar definition,
source and catalog identities, history, units and assumption evidence. Numeric
arrays are read-only copies; metadata is JSON compatible. Nonfinite
diagnostic scalar parameters become `None` in metadata while numeric arrays
retain NaN or infinite endpoints.

## Source estimator and coupled occurrence

Let n be the count of complete observed years and N the number of strict
above-threshold original storms. The occurrence estimate is `N / n`. A coupled
year-bootstrap draw selects exactly n complete-year labels with replacement,
retains every original storm in those years and fits the selected storm scalars.
Its occurrence estimate is its own `N_star / n`. Count and GPD parameters are
refit from the same draw. A fitted rate is never paired with an unrelated mark
resample.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
coupled = uq.run_rainfall_fitted_parent(
    parent, [0.0, 25.0, 50.0, 100.0], aeps=[0.1, 0.01, 0.001],
    method="coupled_year", n_replicates=1000, seed=12345,
)
# Reproduce one observed-year draw and inspect its coupled parent and rate.
refit = uq.resample_rainfall_fitted_parent(parent, coupled["sampled_years"][0])
check = uq.evaluate_rainfall_parent_refit(refit, coupled["depth"], aeps=coupled["aep"])
```

For sorted positive threshold excesses `x_i`, i=1,...,N, the frozen source
estimator uses two unbiased sample L-moments:

```
L1 = mean(x)
L2 = sum((2*i-N-1)*x_i) / (N*(N-1))
xi = 2 - L1/L2
sigma = L1*(L1/L2 - 1)
```

`xi` is the hydrologic shape convention, positive for a heavy upper tail.
Numerics uses `kappa = -xi`. The source estimator needs at least four retained
exceedances. Insufficient counts, zero L2, invalid scale, nonfinite parameters
and a bounded fitted endpoint excluding an observed excess retain failed-fit
diagnostics. Raw fitted parameters and support warnings remain inspectable.
Unusable rows are never silently dropped or redrawn.

The fixed basin hit probability `p_hit` thins the occurrence rate once. For
depth q at or above the fixed threshold u,
`annual_CDF(q) = exp(-(N/n)*p_hit*GPD_survival(q))`. For `0 <= q < u`, the
CDF is `exp(-(N/n)*p_hit)`; below zero it is zero. Thus the annual distribution
retains its no-event atom at zero and its gap below the positive threshold.
The mapped continuous GEV agrees with this Poisson law only at/above u; it must
not replace the no-event lower-tail convention. Hit probability is conditional
and fixed, with no refitting or uncertainty implied by this product.

## Parametric comparison and expected annual distribution

The parametric bootstrap simulates the same n observation years from the
source fitted Poisson–GPD law. Counts and positive threshold excesses are
generated together, then refitted by the same two-L-moment estimator. This is a
conditional parametric comparison at the observed exposure, distinct from
resampling observed year blocks. Empty or insufficient-count simulated records
retain their own states; increasing the replicate count does not erase them.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
parametric = uq.run_rainfall_fitted_parent(
    parent, [0.0, 25.0, 50.0, 100.0], aeps=[0.1, 0.01, 0.001],
    method="parametric", n_replicates=10000, seed=12345,
)
mean_cdf = coupled["mean_annual_cdf"]
mean_status = coupled["metadata"]["mean_annual_cdf_status"]
quantile_limits = coupled["annual_quantile_interval"]
limit_reasons = coupled["annual_quantile_interval_status"]
```

Each run exports count, observation-year exposure, domain and thinned rates,
threshold, scale, hydrologic shape and endpoint vectors of length B.
`fit_available`, `fit_status` and per-row warnings retain all refit failures.
Observed-year runs export `sampled_years` and `year_multiplicities` with shape
`(B, n)`. Parametric runs have `(B, 0)` label/multiplicity arrays because their
rows are generated records rather than resampled original-year labels.

`raw_annual_cdf` has shape `(B, Q)` and `raw_annual_quantile` has shape `(B, A)`.
These arrays are explicitly raw diagnostics, including valid-parameter laws
from a fit that fails the observation-support check. A zero-count raw diagnostic
has a point mass at zero, while the source's minimum-count rule still makes its
parent fit unavailable. Single-refit evaluation separately exposes usable
`annual_cdf` and `annual_quantile`; unavailable usable laws stay NaN.
`fit_parameters` retains the eight-column raw row/matrix in the order
`[N, n, domain_rate, effective_rate, threshold, scale, xi, upper_endpoint]`.
Count columns remain floating arrays to preserve NaN when a source fit prevents
generation of a parametric world. An ungenerated record is never reported as a
zero-event world. Its status explicitly states that no world was generated.
Its unavailable count and rates are `None` in scalar metadata and remain NaN
in the raw numeric row; an actual empty observation retains count/rate zero.

Aggregation returns `mean_annual_cdf` with shape `(Q,)`. Any unavailable
fit prevents that all-row mean and returns NaNs with explicit status.
`annual_quantile_interval` has shape `(A, 2)` and uses raw Type-7 percentile
limits; any unavailable fit or nonfinite required ordinate prevents its
interval. The per-ordinate statuses are retained. Raw limits receive no
monotonic enforcement or support clamping. `gev_parameters` from single-refit
evaluation describes only the continuous at/above-threshold mapped tail.

The expected rainfall distribution averages conditional **annual CDFs** over
all declared replicate rows. It does not average quantiles. A failed fit or
unavailable conditional CDF cannot be removed and followed by success-only
renormalization. Such failures prevent an unconditional expected-CDF claim and
remain explicit. Likewise, the direct-predictive comparison must hold one fitted
parent and its coupled rate throughout each synthetic year.

## Same-record catalog patterns

Coupled refits also expose `storm_multiplicities` indexed by every original
catalog storm. These equal the original-year draw counts for selected scalars;
marks at or below the fitted threshold have zero multiplicity. The counts sum
to the refit's N. Parametric worlds have no original pattern identities and
export an empty pattern-count axis rather than inventing a correspondence.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
binding = uq.bind_rainfall_parent_patterns(
    refit, depth_table,
    critical_duration_hours=72.0, depth_units="mm",
    basin_magnitude_evidence="Original scalars use this basin and its 72-hour metric.",
    band_probability_ends=[0.5, 0.9, 1.0],
)
sampler = binding["native"]  # a stochastics.sampling.events.SstEventSampler
```

`depth_table` is the existing prepared `TranspositionDepthTable` of the exact source catalog.
Binding preserves its physical rainfall and geometry. It requires an available
same-record refit, record-count occurrence, hit probability one, matching units
and duration, and explicit evidence for the basin magnitude. Domain marks with
nonunit hit thinning, generated parametric records, unsupported fits or another
catalog are refused. The refitted parent, pattern selection and sampler occurrence
rate all use the same N/n. The binding metadata links refit, sampler and evidence
fingerprints and can be saved with the [portable product](rainfall-products.md).

Neither bootstrap chooses an effective record length, changes an information
method or qualifies coverage. Fixed-threshold fitting does not perform
threshold reselection. Reselection needs the original candidate record and an
explicit, verified selection contract before it can be implemented.

The fixed-threshold F07 confirmation retained 5,000 fresh original-source
independent Poisson/GPD worlds per interval cell. None of its six 50/100/500-year
depth cells passed the coverage gate: full-denominator coverage was 86.56–88.44%.
Required-refit failures remained in those denominators. The completed independent
archive audit and review preserve this failure; the API remains conditional and
unqualified. This interval study does not establish coverage for mean-CDF products,
same-record pattern binding, other observation designs or real catalogs.
