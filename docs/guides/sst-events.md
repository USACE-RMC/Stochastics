# SST events for external consumers

`stochastics.sampling.events` prepares independent event draws and exports their full
likelihood ratios. External consumers can run their own Poisson arrival process,
occurrence times, hydrology, wind, capacity and failure calculations. The samplers and the
products are pure Python and NumPy (the [reference](../reference/sst-events.md) lists the
classes); no .NET runtime is involved.

An annual GEV input is converted to an event GPD at the final operative catalog
rate. Imported POT GPD input carries a reference rate that must agree with that
catalog rate. Fit a basin-average POT parent to **observed basin-average peaks**,
with explicit declustering, threshold and observed exposure. Catalog selection
scores and transposed depths describe available patterns; they are not the observed
record used to fit that parent.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
import numpy as np
from stochastics.sampling import events as sst_events

# kernels (stochastics.transposition.kernels.ResponseKernels) binds the catalog and basin
# geometry. These example parent parameters are placeholders for an observed-basin fit in the
# same depth units.
parent = sst_events.make_parent(
    "pot-gpd", threshold=20, scale=12, shape=0.1,
    arrival_rate=kernels.catalog.operative_arrival_rate,
    critical_duration_hours=24, depth_units="mm",
)
sampler = sst_events.create_event_sampler(
    kernels, depth_units="mm", critical_duration_hours=24,
    band_probability_ends=[0.8, 0.99, 1.0], parent=parent,
)
uniforms = np.random.default_rng(2107).random((10000, 4))
events = sst_events.sample_events(sampler, uniforms)
sst_events.export_events(sampler, events, "event-product", provenance={"seed": 2107})
sst_events.export_preparation(sampler, "preparation-product", observed_scan=observed_scan)
```

Band cuts are explicit. Tied pattern depths remain together, so actual band
probabilities may differ from requested cuts and some bands may be empty. The
matched parent intervals use those actual probabilities. Proposal probabilities
must be positive in every nonempty band and zero in every empty band. Omitting
them uses the nominal distribution. Deep parent magnitudes use the deepest shape
band; no magnitude cap or redraw suppresses the tail.

Each event supplies the conditional ratio, nominal/proposal band and pair
probabilities, the full event ratio and its logarithm. Under this nominal
conditional design the full ratio is `nominal_band / proposal_band`. For an
external year with the same target/proposal Poisson rate, sum **every** event's log
ratio. Empty years have weight one. Annual capacity is sampled once per year;
conditional wind is an event mark. Ordinary importance sampling divides weighted
annual results by the number of simulated years. It does not divide by the sum of
weights. A proposal that is effective for rare individual events can still produce
large annual weight variance; inspect both event and annual effective sample sizes.

Finite Poisson counts give an empty-year atom `exp(-lambda)` at depth zero. The
GEV correspondence holds at and above the event threshold. Annual-maximum draws
have a different probability scope and cannot be relabeled as these IID events.

`scale_event` converts a selected gridded pattern into subbasin hyetographs. It
uses one common factor based on the full watershed average, including dry area,
and the peak critical-duration window. Whole-pattern scaling preserves the global
peak. Selected-window scaling preserves only the original window and reports the
new global peak separately. No extra areal reduction is applied. For repeated
routing, `stochastics.transposition.scaling.SstStormScaler.write_event` fills reusable
caller-owned buffers.

A routing driver accepts
`design="parametric"`, `parent`, `band_probability_ends`, `depth_units` and `scaling_mode`;
its design is `stochastics.transposition.designs.ParametricTranspositionDesign`. Its internal
integration uses fixed quotas with contributions `pi/E`; those observer records
(`SstFixedQuotaEventMetadata`) deliberately have no IID event ratio. Catalog/rate uncertainty currently requires separately
resolved standalone samplers. Other driver uncertainty sources remain available.

## Checking a product before use

A consumer that reads an exported product checks it first. `validate_parent_support` verifies the selected
identities, the parent-band alignment, the catalog and target depths and the conditional nominal and proposal
probabilities against the prepared support rows; `survivals` reads the product's declared probability scope (annual
scopes invert the Poisson annual CDF, event scopes prefer the stored survival). Neither changes its inputs. The
rules are on [Parent support and survival checks](../reference/validation.md).

<!-- snippet: skip needs the products the first block writes -->
```python
from stochastics.sampling.events import read_product
from stochastics.validation import survivals, validate_parent_support

metadata, arrays = read_product("event-product")
support = {"rows": support_rows}  # the eight-column rows of the matching preparation product, one per pair
validate_parent_support(arrays, metadata, support)
event_survival = survivals(arrays, metadata)
```

## Product contents and reuse

Products contain `manifest.json` plus checked NPZ arrays. Preparation can
also contain `pairs-00000.npz` chunks. `include_pairs=False` creates a compact
summary. Manifests carry version, units, duration, catalog exposure/rate provenance,
parent support, dry and eligible shape masses, actual bands and likelihood scope.
Observed rolling basin depths, annual basin maxima and independently timed cell
maxima retain separate source identity, quality and complete-year eligibility.
Absent observed statistics are marked `not-supplied`. NumPy calibration/diagnostic
summaries are accepted; nonfinite scalar diagnostics use explicit JSON tags such
as `{"nonfinite": "positive-infinity"}`. NPZ missing observations remain NaN.

Pair chunks contain base exposure probabilities, conditioned nominal/proposal pair
probabilities and full event/log ratios. Excluded pairs retain their row identities
but have zero sampling probability, band -1 and undefined ratios. Source dates are
pattern provenance, never simulated event dates. Each NPZ has a SHA-256 checksum,
declared column shape and dtype; readers reject mismatches and unknown scopes.

Version 1.1 event and annual products also include `support.npz`: unique selected
pair identities, actual duration depths and peak starts, and their prepared
conditional target/proposal probabilities. Export validates these against the prepared
sampler's support (`copy_support_rows`), not against copies of the supplied event columns. Pass the original
batch returned by the sampling function to its exporter: batches retain their
generating sampler identity, and exporting with different parent, geometry,
eligibility, or proposal settings fails. Converting the original IID batch to an
ordinary `dict` discards that binding; draw separate batches for separate exports.

Readers check physical scaling, band support, annual empty-event semantics and
the GPD/GEV quantile equations without any sampler. Generic annual-distribution adapters
include bulk quantile replay references (`RainfallEventParent.quantile_rows`); these check
consistency with the generating adapter, not an independent implementation of every parent.
Version 1.0 products remain readable with analytic-law, range and weight checks,
but lack the new selected-support provenance. Checksums and context bindings
detect accidental corruption or misattribution; they are not signatures proving
authorship of a deliberately rewritten product.

<!-- snippet: skip reads the products the first block writes -->
```python
from stochastics.sampling.events import read_product, iter_pair_chunks

metadata, arrays = read_product("event-product")
for pairs in iter_pair_chunks("preparation-product"):
    eligible = pairs["band_index"] >= 0
    weights = pairs["event_likelihood_ratio"][eligible]
```

Additive identities separate rainfall, geometry/duration metrics, exposures,
parent/rate and proposal settings. The legacy catalog fingerprint remains intact.
Pass an existing `depth_table` to `create_event_sampler` to reuse its peak/window
arrays after compatible rate/exposure edits; parent/proposal edits never require
new rainfall enumeration. Changed rainfall, climatology, geometry or duration
invalidates reuse. Saved block-total enumeration is reusable as a duration metric
only when every complete block exactly covers that duration.

## Observed parent fitting and annual sampling

Fit the POT GPD to `BasinScanResult` observations with `stochastics.gridded.pot.fit_observed_pot`.
The helper accepts fixed-basin scans and selects separated hourly peaks. It rejects
catalog arrays. Choose a critical duration, separation and target rate explicitly.
The threshold falls between the last retained and next excluded peaks. Valid
hourly start count divided by 8765.82 gives exposure; missing windows do not count.
The returned rate is the integer peak count divided by that exposure. Apply this
same rate to the catalog and POT parent. A boundary tie rejects rather than
silently changing the retained count. This is a reproducible fitting method, not
evidence that the selected threshold, declustering or stationary Poisson/GPD model
is adequate for a particular assessment.

<!-- snippet: skip needs an observed AORC scan of the basin -->
```python
from stochastics.gridded.pot import fit_observed_pot

fit = fit_observed_pot([observed_scan], duration_h=24,
                      target_arrival_rate=15, minimum_separation_h=72)
# Use fit["arrival_rate"], not the rounded threshold-selection target 15.
```

`sample_annual_maxima` draws directly from the mapped GEV and then selects a
nominal pattern in the matching severity band. Annual weights are one. An explicit
`below_threshold="zero-event"` policy represents the finite Poisson model: below
the POT threshold, annual depths become zero and pattern indices are -1. Its
GEV correspondence holds above the threshold. `below_threshold="scale"` retains
continuous GEV annual depths below the threshold, using the lowest pattern band;
negative rainfall fails explicitly. This second law is a continuous annual model,
not the complete POT Poisson process. `export_annual_maxima` uses a separate
`annual-maximum` product contract that cannot be passed to the IID event writer.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
annual = sst_events.sample_annual_maxima(
    sampler, rng.random((10_000, 3)), below_threshold="zero-event")
sst_events.export_annual_maxima(sampler, annual, "annual-product")
```

## Accumulating complete Poisson years

The pure NumPy `stochastics.sampling.annual.accumulate_years` retains every event log likelihood,
including nonmaximum events. An empty year has weight one. `estimate_exceedance`
divides weighted exceedance totals by the number of simulated years and reports
Monte Carlo standard errors and year ESS. It labels optional self-normalization
separately. Source dates never supply event occurrence times. Target and proposal
Poisson counts must use the same operative rate for this event-only ratio.

Consumer-owned annual capacity is drawn once per year and reused for every event.
Wind and other event marks can be sampled conditionally on storm magnitude. If
their proposal differs from the target conditional law, their ratios must also
enter each complete event ratio. Using the maximum event's ratio alone, dividing
by weight sum as though it were ordinary IS, or reusing plotting weights changes
the estimator. The repository example `examples/sst_event_process.py` consumes
JSON/NPZ event products and saved count arrays with NumPy alone. The independent
check in `verification/python/sst_poisson_consumer.py` compares a marked process
with conditional wind and annual capacity against closed-form probabilities.

A recipe can carry the years itself. `stochastics.recipe.sst.generate_sst_iid(sampler,
grid=grid, master_seed=seed, years=Y)` draws the Poisson count of every synthetic year
from the stream `IndependentEvents:YearCounts` (the parent-strata `iid-event` scope uses
`ParentEvents:YearCounts`), draws the events exactly as `events` equal to the counts' sum
would, and writes `year_id` and `counts.synthetic_years`; the post-processor's
`PoissonEvents` measure then reads the recipe with no consumer-owned counts.
`poisson_year_counts(sampler, Y, master_seed=seed)` returns the counts. A cloud-compute
run plans this recipe once and slices it (`stochastics.recipe.slices`): it has one job per
event, `poisson_year_counts(sampler, Y, master_seed=seed).sum()` of them.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import PoissonEvents
from stochastics.postprocess.table import EventTable
from stochastics.recipe.sst import generate_sst_iid

recipe = generate_sst_iid(sampler, grid=grid, master_seed=17, years=1_000)
# route every row, then: assemble(EventTable.from_recipe(recipe, responses), PoissonEvents())
```

Reported standard errors describe simulation error conditional on the fitted
parent. They do not describe rainfall-model adequacy or parameter uncertainty.
The year-block bootstrap (`StormCatalogSource` and the `uq` year-block preview)
resamples every observed year, the zero-event years included, through
`observation_years`; declare them when the record's observed years are known.

## Parent strata and conditional pattern proposals

Use `sst_parent.make_stratification` for the same bins and four within-bin rules
used by the rainfall and volume recipes. Prepare `create_parent_sampler`
from an aligned event sampler. `pattern_depth_exponent` optionally tilts the
conditional pattern/placement proposal toward deeper patterns within each
alignment band. The target parent and catalog exposure measure stay fixed.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.sampling import parent_strata as sst_parent
magnitude = sst_parent.make_stratification(number_of_bins=20,
    rule="ImportanceWeighted", scale="Normal")
full = sst_parent.create_parent_sampler(aligned, magnitude,
    pattern_depth_exponent=0.1)
batch = sst_parent.sample_parent_events(full, rng.random((n_events, 3)),
    weight_scope="iid-event")
sst_parent.export_parent_events(full, batch, "event-product")
```

Each record carries `parent_weight`, conditional nominal/proposal pair
probabilities, `conditional_likelihood_ratio`, and their `combined_weight`.
Alignment-band mass already enters the parent/pattern joint definition; it is
not multiplied again. The two sampling modes are deliberately different:

- `fixed-quota-event` and `fixed-quota-annual` delegate to the existing
  `MagnitudeStratification.sample_bin`. Midpoint and uniform-variate rules are
  quadrature conventions; ImportanceWeighted self-normalizes within each bin.
  End-bin weights include tails beyond their sampled bounds. This matches the
  rainfall/volume convention and is not unbiased full-support IID sampling.
- `iid-event` and `annual-maximum` reuse those interior cuts, extend the first
  and last intervals to 0 and 1, and sample uniformly in probability within each.
  An optional positive proposal over parent bins contributes mass/proposal to
  the full likelihood. The fixed-quota within-bin rule does not affect IID draws.

Only `iid-event` has `event_likelihood_ratio` and `log_event_likelihood_ratio`.
The external Poisson example accepts this product and sums **every** event log
ratio, with the same lambda for parent and catalog. Annual draws have annual
likelihoods; fixed quotas have integration weights. All products reload with NumPy
alone and check component weight identities. Annual `zero-event` and `scale`
policies retain the same explicit lower-tail semantics as direct GEV sampling.

For internal routing, pass `parent_stratification=magnitude` and optionally
`pattern_depth_exponent` to the parametric design.
All three modes use the parent-first fixed-quota adapter. Multipliers use the
existing Multipliers seed stream and joint conditional pairs use Storms; the
Placements stream retains its draw count. Observer metadata exposes parent and
conditional weights. No batch renormalization is applied after their product.
Driver Monte Carlo standard errors are NaN for composed quadrature because the
legacy equal-share binomial formula does not estimate that uncertainty. External
IID consumers use independent-year ordinary-IS standard errors instead.

`minimum_pattern_depth` is an optional strict eligibility cutoff, in catalog
units, on `create_event_sampler` and the parametric driver. Zero is the default.
A positive cutoff removes shallow patterns only, not parent magnitudes, and does
not thin lambda. The preparation identity, eligible mass and cutoff are exported.
Choose this threshold from pattern adequacy evidence; no automatic multiplier
cap, tail clipping or redraw is used.
