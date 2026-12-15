# stochastics.uncertainty.uq
Complete-year rainfall bootstrap, smaller-sample and circular jackknife functions reweight
exact rainfall products. They preserve every storm within its original observation
year and reuse prepared physical depths. Bootstrap curves, jackknife intervals and
year influence retain their observation and rate provenance. These functions are the
dictionary surface of the classes in `stochastics.uncertainty` (see
[Rainfall uncertainty classes](uncertainty.md)): they take and return those objects and keep
fixed product keys, array types and metadata texts, so the
saved [rainfall products](rainfall-products.md) are byte-identical. They remain conditional and
unqualified for general interval coverage. These functions never compute or report an
equivalent record length; the SST ERL step is `stochastics.uncertainty.erl` (see the coverage
section below).

## Frozen synthetic confirmation

The completed independent archive audit covers 15,000 original-source worlds,
324 predeclared cells and 5,000 worlds per cell. No F06 smaller-sample cell passes
the exact-bound coverage gate; 48 of its 288 cells are wholly unavailable. None of
the nine circular-delete-5 comparator cells passes. Three ordinary F02 bootstrap
cells pass: intensity, annual AEP and depth at the independent f0 50-year target.
Their full-denominator coverage is 94.04%, 94.04% and 93.92%, respectively, with
simultaneous lower bounds above 92.5% at per-cell error 0.05/324.

Those bounded passes concern original source-double arithmetic, 47 complete
observed years and the frozen Poisson/GPD/thinning design. They do not establish
general float32 equivalence, real-catalog coverage or other observation
designs. The dependent f1/f2 targets are the original population SST intensity,
its annualized AEP and inverse depths; actual annual process-maximum coverage is
not assessed. All failures remain in the denominator, and public qualification
labels and defaults are unchanged. The replacement Bickel–Sakov rule and subset
adjacent-KS heuristic retain their distinct scientific scope.

## Complete-year rainfall bootstrap

First prepare an exact rainfall curve with an explicit observation history using
`stochastics.catalog.observation.make_observation_history` and `exact_curve.prepare_exact_rainfall_curve`.
An observed complete year without a retained storm is a real zero-event sampling
unit. A declared unobserved year is omitted. The bootstrap never infers archive
completeness from storm dates or fills a missing year with zeros.

<!-- snippet: skip needs an exact rainfall curve prepared on a study's storm catalog -->
```python
import numpy as np
from stochastics.uncertainty import uq

# curve is an exact rainfall curve bound to the archive's observation history.
bootstrap = uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
result = uq.run_rainfall_bootstrap(
    bootstrap, np.array([0.0, 25.0, 50.0, 100.0]),
    n_bootstrap=1000, seed=12345,
)

# Curve values have shape (replicates, depth ordinates).
annual_curves = result["annual_exceedance"]
# Explicit year labels make each draw reproducible and inspectable.
replicate = uq.resample_rainfall_bootstrap(bootstrap, result["sampled_years"][0])
check = uq.evaluate_rainfall_replicate(replicate, result["depth"])
quantiles = uq.rainfall_replicate_quantiles(replicate, [0.1, 0.01, 0.001])
```

`prepare_rainfall_bootstrap` requires a rate policy. Let `n` be the count of
complete observation years, `N` the original number of retained storms, and
`N_star` the number retained by a replicate. Each ordinary bootstrap replicate
draws exactly `n` year labels with replacement.

| Policy | Replicate occurrence rate | Applicable provenance |
|---|---|---|
| `record_count` | `N_star / n` | Original `RecordCount` only |
| `scale_catalog_rate` | `original_rate * N_star / N` | Keeps the original rate source and fixed calibration/count-rate ratio |

The second policy is explicit conditional scaling. It does not refit a calibrated
rate, sample rate-fitting uncertainty, or account for dependence between a fitted
rate and the retained storm record. The result preserves the original source,
policy and fixed factor. An identity draw reproduces the original operative rate up to the exposure-rounding tolerance below.

Eligibility requires the catalog's record length and every storm's exposure to
equal `n` years. All storm exposures must be identical. A common exposure and
record length within a relative tolerance of `1e-12` of `n` are accepted as
roundoff and canonicalized to the integer year count for resampled exposure and
record-count rates. Complete years must share the source identity, spatial support
fingerprint and selection threshold. Any partial year is refused, even if it has
no retained storms. Mixed exposure, changing detection, partial histories and
threshold reselection require separate methods. Storms retain their original
blocks and are assigned by original start year; resampling does not make their
within-year placements independent observations. Independent year draws assume
exchangeable observation-year blocks for the intended statistic; they do not
preserve dependence across years or establish stationarity.

A draw containing only observed zero-storm years is valid. Its occurrence rate,
event survival, exceedance intensity and strict annual exceedance are zero; its
annual maximum is zero with probability one. Inclusive annual exceedance at zero
is therefore one. Its exact support is empty and every annual quantile, including
the zero-AEP endpoint, is zero. Nonempty replicates keep their own finite support
ceiling; rare quantiles at that ceiling do not establish climatological tail
support.

Bulk results contain the depth grid, event survival, exceedance intensity and
annual exceedance matrices; sampled-year and year-multiplicity matrices; and
per-replicate counts, exposure sums, rates, annual zero masses and maximum depths.
The multiplicity columns follow `metadata["bootstrap"]["years"]`. Metadata includes
method/version, result and preparation fingerprints, rate policy,
observation history, physical metric and probability context, units, duration,
source catalog and the `unqualified-rainfall-bootstrap` status. Metadata is JSON
compatible; numerical arrays can be stored in NumPy formats. These exports are
analysis records, with no standalone restore or tamper-validation protocol.

`run_rainfall_bootstrap` uses the cached year contributions for the requested depth
grid. It does not repeat placement enumeration, routing, or support sorting for
every draw. Explicit `resample_rainfall_bootstrap` retains full support for
atom-aware quantiles. Increasing the replicate count addresses Monte Carlo
stability of this resampling experiment; it does not establish coverage. Smaller
sample bootstrap and year subsampling are separate methods, and selecting a
sample size does not set effective record length.

## Smaller-sample year bootstrap and subsampling

`prepare_rainfall_smaller_sample` shares complete-year eligibility with the
ordinary bootstrap. `sampling="with_replacement"` draws year labels with
replacement; `sampling="without_replacement"` draws distinct complete-year
labels. Both preserve all storms within a year and include observed zero-storm
years. Here **n and m count complete observation years**. They do not count
storms, placements, effective samples or simulated annual maxima. No missing
archive year becomes a zero-event observation.

<!-- snippet: skip needs an exact rainfall curve prepared on a study's storm catalog -->
```python
sampler = uq.prepare_rainfall_smaller_sample(
    curve, rate_policy="record_count", sampling="with_replacement",
    experimental=True,  # refused without it: coverage is unqualified
)
n = sampler.observation_year_count

# Three predeclared powers: floor(n**gamma), gamma in {.5, .7, .9}.
sizes = uq.rainfall_sample_size_candidates(n, rule="fixed")
runs = {
    int(m): uq.run_rainfall_smaller_sample(
        sampler, [25.0, 50.0, 100.0], sample_year_count=int(m),
        n_replicates=1000, seed=12345,
    )
    for m in sizes
}
draw = next(iter(runs.values()))
replicate = uq.resample_rainfall_smaller_sample(sampler, draw["sampled_years"][0])
check = uq.evaluate_rainfall_smaller_sample(replicate, draw["depth"])
exact_depths = uq.rainfall_smaller_sample_quantiles(replicate, [0.1, 0.01])
```

Explicit and random draws require `1 <= m <= n`. For a draw retaining `N_star`
storms, `record_count` recomputes the rate as `N_star / m`. Conditional
`scale_catalog_rate` holds `k = original_rate / (N/n)` fixed and uses
`k * N_star / m`. The operative denominator is the selected observation-year
exposure, including empty selected years. This is essential when `m < n`;
holding the original rate while changing storm weights estimates a different
quantity. Calibrated or user-specified rate provenance remains explicit and its
fitting uncertainty is outside this conditional construction. An all-empty draw
has zero occurrence and the same inclusive-zero convention as the ordinary
bootstrap. The ordinary `resample_rainfall_bootstrap` continues to require n
draws; its contract is unchanged.

`run_rainfall_smaller_sample` returns read-only NumPy arrays. Rainfall matrices
have shape `(B, Q)`, `sampled_years` has shape `(B, m)`, and
`year_multiplicities` has shape `(B, n)`, with columns following
`metadata["sampler"]["years"]`. Summary vectors retain storm count, exposure
sum, rate, zero annual mass and support ceiling. `native` retains the immutable
`RainfallSmallerSampleResult` for root calculations. Metadata contains replacement mode, m, n,
seed, rate policy and factor, method and result fingerprints, and the original
history, metric, context, units and source identities. Metadata is JSON
compatible; numerical arrays can be saved separately. This export provides no
standalone restore or tamper-validation protocol.

### Declared normalized roots

Sampling alone does not establish a root. `make_rainfall_root_assumptions`
requires explicit evidence for independent stationary complete-year units,
finite positive year variance and a fixed rate factor. Missingness and
cross-year storm/dependence conditions must be declared where relevant; a gap
or a year boundary cannot be silently ignored. A caller declaration is a
conditional assumption, not an automatic scientific qualification.

<!-- snippet: skip needs an exact rainfall curve prepared on a study's storm catalog -->
```python
# Supply these assertions only when justified by the observation design.
assumptions = uq.make_rainfall_root_assumptions(
    independent_stationary_complete_years=True,
    positive_finite_year_variance=True,
    fixed_rate_factor=True,
    evidence="The predeclared iid complete-year design and fixed rate factor.",
    missingness_ignorable=True,
    year_boundary_independence=True,
)
roots = uq.rainfall_normalized_roots(
    draw, statistic="intensity", ordinate=50.0,
    assumptions=assumptions, alpha=0.05,
)
limits = roots["interval"]
reason = roots["metadata"]["status"]
```

At fixed depth q, a year's nominal placement-tail sum is `Y_y(q)`. For equal
complete exposure, the intensity is `k * mean(Y_y(q))`; a replicate
uses the m selected years. Under the declared iid, stationary, finite positive
variance conditions, the regular candidate uses
`sqrt(m) * (T_star_m - T_n)`. `statistic="intensity"` uses this fixed-depth
intensity; `statistic="annual_aep"` uses `1-exp(-intensity)` under its smooth
transform argument. The full record uses rate `sqrt(n)`.

For empirical root quantiles `c_lo, c_hi` at `alpha/2, 1-alpha/2`, interval
inversion returns `[T_n-c_hi/sqrt(n), T_n-c_lo/sqrt(n)]`. Reversed endpoints
are required. This is a centered-root interval, distinct from scaling ordinary
percentile endpoints. The Numerics type-7 quantile convention is retained. Raw
limits are not clamped to probability domains or monotonicized.

Intensity roots evaluate the equivalent centered unnormalized contribution
contrast before scaling. Inversion uses the same full/draw operator and an
algebraically equivalent numerator form, so an exactly zero count-based limit
does not acquire a negative rounding residual from repeated normalization.
All raw arrays remain available; domain checks stay strict. The arithmetic
version is part of the fingerprint. F02's ordinary bootstrap is unchanged.

The F06 annual quantile and full depth/log-depth center invert the same grouped
strict tail used by forward AEP queries. Exact equality stays on the first
qualifying physical atom. The inverse caches its atom rows once per draw;
it does not interpolate or apply a tolerance at a boundary.

Depth/log-depth statistics read a fixed AEP and require a separately declared
smooth, unique, positive interior target with a finite negative local slope.
Use `smooth_interior_slope_magnitude` and `smooth_interior_evidence` only with
that support. Finite empirical atoms do not prove a limiting smooth quantile
law. Annual zero mass, endpoint/ceiling saturation, unsupported atom behavior,
zero-log values, degenerate contributions and nonfinite estimates/roots retain
explicit unavailable states. A square-root law for an extreme endpoint is not
assumed. Subsample roots retain their finite-population behavior; no generic
finite-population correction is imposed. Without-replacement m=n is a
degenerate subset, distinct from an ordinary n-out-of-n bootstrap.

For log-depth roots, `estimate` and `full_estimate` are on the log scale.
Inversion exponentiates only after reversing the log-root endpoints; the final
interval is in depth units. `raw_estimate` and `raw_full_estimate` retain the
original exact depths, including zero. Metadata represents nonfinite scalar
estimates as `None`; numeric arrays retain their NaNs.

Root products retain every replicate `estimate`, `raw_estimate`, `root` and `replicate_status`,
including failed or empty draws. Unavailable intervals are NaN. Metadata retains
the status and separate interval domain/support status, full estimate, statistic, ordinate, assumptions and their
evidence/fingerprint, original result provenance, and unqualified status. No
failed draw is filtered, zero floored, or scientifically unsupported condition
inferred by the dictionary layer: the underlying classes own every probability and root calculation.

### Candidate selection and its limits

<!-- snippet: skip needs an exact rainfall curve prepared on a study's storm catalog -->
```python
selected = uq.select_rainfall_sample_size(
    sampler, statistic="intensity", ordinate=50.0, assumptions=assumptions,
    n_replicates=1000, seed=12345,
)
m = selected["metadata"]["selected_sample_year_count"]
candidates = selected["candidates"]
distances = selected["adjacent_ks"]
reasons = selected["adjacent_status"]
```

The Bickel-Sakov candidate grid is `ceil(.75**j*n)` in descending order from n
through one, with duplicate sizes removed. Adjacent empirical normalized-root
distributions use the same statistic and assumptions and are compared by KS
distance. All neighboring grid pairs remain in the export: an unavailable
candidate is never skipped to connect nonadjacent sizes. The largest exact
minimizer is selected. `minimizing_sample_year_counts` retains ties, and a
selected count of zero means selection is unavailable.

Each candidate retains its roots, estimates, status, interval and complete draw
product in `candidate["draws"]`, including m, rate/exposure and sampled-year
diagnostics. Adjacent larger/smaller sizes, distances, unavailable reasons,
selection scope, seed and fingerprints are explicit. With-replacement
selection is a conditional Bickel-Sakov candidate under its limiting-law
assumptions. The analogous arbitrary year-subset comparison has a separately
labeled heuristic scope; small KS distances do not prove subsampling
consistency, iid years or valid coverage.

The fixed powers and geometric selection are rainfall uncertainty candidates.
Selecting m supplies no effective record length or coverage qualification.
Selection and all declared assumptions must be included inside every outer
validation world before a coverage claim. No function here computes or reports an
equivalent record length.

## Circular complete-year rainfall jackknife

The jackknife uses the same complete-year eligibility rules and mandatory rate
policy as the bootstrap. It removes adjacent positions in the chronological list
of **complete observed years**, with circular wraparound. Observed zero-storm years
participate; unobserved calendar gaps do not. Adjacent positions may therefore
bridge a documented missing year. This convention does not prove independence,
stationarity or a continuous calendar record.

<!-- snippet: skip needs an exact rainfall curve prepared on a study's storm catalog -->
```python
jackknife = uq.prepare_rainfall_jackknife(curve, rate_policy="record_count", experimental=True)
aeps = np.array([0.5, 0.2, 0.1, 0.02, 0.01, 0.002, 0.001])

# Five-year deletion is the frozen reference; retain the declared grid.
result = uq.run_rainfall_jackknife(jackknife, aeps)
intervals = (result["lower"], result["upper"])
reasons = result["status"]

# Predeclared sensitivity choices, each with its own result fingerprint.
sensitivity = {
    d: uq.run_rainfall_jackknife(jackknife, aeps, delete_count=d)
    for d in (3, 5, 7)
}

# Inspect the exact support and rate of one circular deletion.
deletion = uq.delete_rainfall_years(jackknife, start_index=0, delete_count=5)
curve_values = uq.evaluate_rainfall_deletion(deletion, [0.0, 25.0, 50.0])
quantiles = uq.rainfall_deletion_quantiles(deletion, aeps)

# Delete-one produces a separate diagnostic with no intervals or log SEs.
influence = uq.rainfall_year_influence(jackknife, aeps)
```

For `n` complete years and deletion size `d`, each state retains exactly `n-d`
years. `record_count` computes `retained_storm_count / (n-d)`.
`scale_catalog_rate` holds `k = original_rate / (original_storm_count / n)` fixed
and computes `k * retained_storm_count / (n-d)`, preserving the original rate
source. These rates use the retained observation exposure, including its empty
years. They do not refit a calibrated rate. No additional hit factor is applied
to the full placement measure.

`run_rainfall_jackknife` accepts `d` in `{3, 5, 7}`; its default is five. For
`n > d` it retains all `n` circular deletion states. For a short record it returns
`ShortRecord` status, NaN intervals, and zero deletion rows. Explicit
`delete_rainfall_years` also accepts `d=1` for inspection but requires `n>d`;
delete-one is refused by the interval runner. A retained catalog with no storms
is a valid zero-occurrence curve, with every annual quantile zero. A retained
catalog of dry storms has a positive occurrence rate and a zero-depth event atom.
The explicit-deletion metadata distinguishes these cases.

### Interval algebra and unavailable results

The routine centers the log-space jackknife SE on the **mean deletion log
estimate**, using the factor `(n-d)/(d*n)` on the sum of squared log deviations.
Its interval is centered on the **full-catalog estimate**, with no bias correction
or pseudovalue substitution. The confidence level defaults to `0.95` and must lie
strictly between zero and one.

The returned `se_log_raw`, `lower_raw` and `upper_raw` preserve the unenforced
product. Enforcement takes a running maximum of the SE toward rarer AEPs,
recomputes the limits, takes a running maximum of each limit, and finally caps
both limits at the full catalog's finite maximum depth. This is the frozen
reference convention. Raw limits are retained for diagnosis; enforced limits
remain unqualified for coverage.

The grid must be nonempty, finite, inside `[0, 1]`, and strictly decreasing from
common to rare AEP. It is never sorted silently. Grid refinement can change the
running-maximum enforcement and thus is part of the estimator's identity. Every
full/deletion quantile still comes from the complete exact support, independently
of the reporting grid, without interpolation across ties.

Zero or nonfinite estimates cannot enter log intervals. Every deletion estimate
is retained, with no epsilon floor and no failed-state removal. Unavailable
ordinates stay NaN and do not become available through monotonic enforcement.
Status codes and their `RainfallJackknifeStatus` names explain the reason:

| Code | Status | Meaning |
|---|---|---|
| 0 | `Available` | All estimates needed for this log interval are valid. |
| 1 | `ShortRecord` | Too few complete years for the declared deletion size. |
| 2 | `NonPositiveFullEstimate` | The full-catalog estimate is zero or negative. |
| 3 | `NonFiniteFullEstimate` | The full-catalog estimate is nonfinite. |
| 4 | `NonPositiveDeletionEstimate` | At least one deletion estimate is zero or negative. |
| 5 | `NonFiniteDeletionEstimate` | At least one deletion estimate is nonfinite. |
| 6 | `NonFiniteStandardError` | The SE cannot be represented as finite. |
| 7 | `NonFiniteLimits` | A computed limit is nonfinite; raw values remain inspectable. |

### Bulk products and influence

All numerical probability, quantile, SE and enforcement calculations run in the
pure-Python implementations (`stochastics.uncertainty.jackknife`); products hold copies, so
changing an exported array does not change the result.

| Result key | Shape and interpretation |
|---|---|
| `aep`, `full_estimate` | `(Q,)`; grid and full-catalog exact depths. |
| `deletion_quantiles` | `(deletions, Q)`; all exact deletion depths. |
| `deleted_years` | `(deletions, d)`; original labels in circular deletion order. |
| `retained_years` | `(deletions, max(n-d, 0))`; original chronological labels. |
| `retained_year_count`, `storm_count`, `exposure_sum`, `arrival_rate`, `zero_annual_mass`, `maximum_depth` | `(deletions,)`; each state's exposure, rate and support ceiling. |
| `mean_deletion_log`, `se_log_raw`, `se_log`, `lower_raw`, `upper_raw`, `lower`, `upper` | `(Q,)`; raw and enforced algebra. |
| `status_code`, `status` | `(Q,)`; status code and its name. |

Metadata includes the declared confidence/deletion size, full-catalog ceiling,
`sst-circular-year-jackknife-v1` method identity, result/preparation fingerprints,
complete-year labels, fixed rate factor and original curve's units, duration,
observation history, physical metric, context and catalog fingerprints. The
qualification status is `unqualified-rainfall-jackknife`. Metadata is JSON
compatible and numerical arrays can be stored in NumPy formats; this is an
analysis export without a standalone restore or tamper-validation protocol.

`rainfall_year_influence` exports `aep`, `full_estimate`, `deleted_years`,
`deletion_quantiles`, `influence`, `status_code`, `status` and metadata. Its deleted
labels have shape `(deletions,)`. Influence has shape `(deletions, Q)` and uses
`(n-1) * (mean_deletion_depth - deletion_depth)`, in the original depth units.
Zero depths are valid for this diagnostic. A one-year record has `ShortRecord`
status and no deletion rows. Its `rainfall-influence-diagnostic` label and lack of
interval/SE fields keep it distinct from an uncertainty interval. Neither result
estimates effective event count, equivalent years or climatological tail support.

## Year-block preview

`year_block_multiplicities` and `year_block_bootstrap_preview` resample every
observed year with replacement, the years without a storm included, so the
replicate storm count varies as a complete-year bootstrap's does.
`year_block_multiplicities` takes `observation_years` (keyword-only and
required): the observed-year count, or the calendar years themselves.
`year_block_bootstrap_preview` takes it optionally and by default uses the
common exposure window. Their year draws are the named PCG64 stream
`UQPreview:YearBlocks` (`uq.YEAR_BLOCK_STREAM`, drawn through
`stochastics.random.generator(seed, "UQPreview:YearBlocks")` with `seed` the
master seed), and the preview records it in `PreviewBands.random_stream` as
`{"generator": "PCG64", "master_seed", "stream"}`. The per-replicate effective
sample sizes are those of the event weights each replicate uses. The observed
zero-storm years enter only through `observation_years`: the storm years alone
cannot identify them.
They reweight a cached routed-response sample and are kept separate from the
exact rainfall functions. Their preview bands are not a qualification of
rainfall or routed-response uncertainty coverage.

::: stochastics.uncertainty.uq

## SST uncertainty coverage (research record)

Coverage cards graded the SST equivalent record length (ERL) step and the bands that use it.
The ERL step is `stochastics.uncertainty.erl`, with H = 0.
Each card was frozen before it ran, and nothing was retuned. The cards and their
raw results are kept with the research study.

**The gate.** Each interval is a nominal 90 % interval, read at seven AEPs, 0.95 to 0.05.
- Its trapezoid-weighted mean coverage must lie in 87–93 %.
- No AEP may fall below 80 %. At 1,000 worlds, a value of at least 77.92 % passes as a marginal pass.
- Sub-basins are graded one-sided: weighted coverage of at least 87 %, with the same floor.

AEPs 0.02, 0.01, 0.002 and 0.001 are reported without a gate.

| Card | Question | Interval graded | Verdict | Weighted coverage, %, and the cells that fail |
|---|---|---|---|---|
| C1 | Real footprints, synthetic parents (9) | storm-rate interval at n_k = ERL·κ̄/κ_k, guarded κ, c re-read in each world | **confirmed**, 9/9 | 87.3–90.2. The Beta passes 9/9 (88.0–90.5). The bootstrap passes 7/9, failing field-03 p1 and p2 |
| C2 | Card 11's parents (21), three basins, Trinity's 43 sub-basins | storm-rate interval, unguarded κ | not confirmed | synthetic parents 20/21: field-06 p2 at 86.5. Basins 2/3 on name-keyed streams: Kanawha AEP 0.05 at 74.7. Sub-basins 43/43 |
| C2K | Fresh parents (21), three basins, Trinity's sub-basins | storm-rate interval, guarded κ | not confirmed | synthetic parents 20/21: field-06 p1 at 84.1, floor 79.8. Basins 3/3: Duwamish 88.5, Kanawha 89.0, Trinity 90.5. Sub-basins 43/43 |
| C3 | ERL with H: null parents (10), planted year effects (40) | storm-rate interval with H | not confirmed | with H, 5/10 nulls pass and 0/40 planted cells. At H = 0, 10/10 nulls pass, and it cannot cover a planted year effect (0/40) |
| C4-L1 | The product's recipe on the three basins' own catalogs | `ratec@recipe` (the product's rate interval, ERL at H = 0) | **confirmed** | Duwamish 88.7, Kanawha 87.6, Trinity 90.0. Sub-basins 43/43, median 92.4 |
| C4-PAR | Simulate-and-refit band, given n independent years from an exact Poisson-GPD parent | `refit` at n = ERL | **confirmed** | Duwamish 89.0, Kanawha 90.8, Trinity 90.0. Rare AEPs 86.5–89.0 |
| C4-PAT | The same band on real storm patterns with planted Poisson-GPD marks, n = each world's own ERL | `refit` | **not confirmed** | Duwamish 84.0, Kanawha 83.1, Trinity 77.6 (lowest AEP 70.6) |

**The Beta (annual-count interval), graded on the same gate.**

| Card | Result |
|---|---|
| C1 | passes 9/9 |
| C2 | passes 13/21 synthetic parents and 3 of 6 basin cells (Kanawha on both streams, Duwamish on name-keyed streams). Over-covers the iid and field parents (93.1–96.2), Trinity (95.3–96.6) and Duwamish on card 5's worlds (93.7). Sub-basins all conservative (97.4–98.4) |
| C2K | passes 13/21 synthetic parents and Kanawha. Over-covers the iid and field parents, Duwamish and Trinity. Sub-basins all conservative (97.7–98.4) |
| C4-L1 | passes Kanawha (87.5). Fails Duwamish (93.1) and Trinity (94.0) by over-covering |
| C4-PAR, read through the parent | fails all three by over-covering (97.7–98.5) |
| C4-PAT, read through the parent | fails all three by over-covering (93.6–96.4) |

Its shape is not the gate's. On C4-PAR and C4-PAT it is near 100 % at AEP 0.95, about 95 % in the middle, and up
again at the rare end. On C1 and at Kanawha (C4-L1) it over-covers AEP 0.95 (97–99.8) and under-covers the middle
(81–89).
At AEP 0.002 and 0.001 its limits are in effect one-sided.

**The Beta is not qualified (over-covers).** `annual-beta` stays a recipe
option, labelled not qualified. It passes C1, the cluster and combined synthetic parents of C2 and C2K, and Kanawha in
C2, C2K and C4-L1. Every failure, on every card, is over-coverage. The storm-rate interval stays the default. It is confirmed in C1 (9/9) and C4-L1 (3/3 basins,
43/43 sub-basins).

**The storm-rate parent band** (`ratec@parent`: the rate interval read through a fitted parent, c = 1, no overlap).

| Card | Result |
|---|---|
| C4-PAR | fails all three by over-covering (93.8–94.9) |
| C4-PAT | passes Duwamish (90.2) and Kanawha (88.9) on the weighted mean. It under-covers the common end (83–85 %) and over-covers the rare end. Fails Trinity (85.5) |

**The year bootstrap** (C4-L1, `boot@refit` and `boot@fixed`): passes Duwamish and Trinity, and fails Kanawha at
AEP 0.05 (76.5 and 75.6).

**What the record supports.**
- At H = 0, the rate interval built on the ERL step covers the basins' annual law from their own 45-year
  catalogs: C4-L1. The simulate-and-refit band is calibrated only when it is given independent years from an
  exact GPD: C4-PAR.
- On real storm patterns, the simulate-and-refit band at the catalog's ERL is 25–40 % too narrow at the
  common end and up to 10 % too wide at the rare end (30–35 % at Trinity). At Duwamish and Kanawha the information
  it needs at the common end is about 65–90 years, against an ERL of 109–122. A candidate cause is the dispersion
  ρ, which is highest just above the threshold, where the single weighted ρ̄ understates it (exploratory).
  Where the pooled law is not a GPD, as at Trinity, the band also inherits the fit's bias, which reaches +11 to
  +14 % at AEP 0.002 and 0.001. So this band carries no general coverage qualification.
- H is not used: it is not quiet at the null, and it cannot cover a planted year effect (C3). The ERL is read at
  H = 0, and a domain that is not homogeneous is to be flagged in the report rather than corrected by H.

**Product parity.** The product's ERL, ρ̄_eff, c, unguarded κ and both intervals' limits agree with the research
code to about 1e-15 on every read of C1, C2 and C2K.
- The guarded κ differs where its guard binds. The research code pools on the depth grid and the product on the
  band's levels.
- Where it differs, the product's n_k moves by a median of 1–2 % and at most 7.7 %.
- By the frozen rule, C2's parity held and C1's and C2K's failed.
- Card PRODUCT-GUARD reran C1 and C2K with the product's guard.
  Neither verdict changes:
  - C1 is confirmed 9/9.
  - C2K stays not confirmed, on the synthetic field-06 p1, which does not read the guard. Its basins pass 3/3
    and its sub-basins 43/43.
- The guard moves coverage by at most 0.4 points at one AEP and 0.1 in a weighted mean. Every other key is
  bit-identical.
