# Storm transposition kernels

The formulation, its assumptions and the verification record are on the technical reference page [Storm-transposition designs](../technical-reference/sst-designs.md).

`stochastics.transposition` holds the response kernels of stochastic storm transposition in
pure Python: the prepared storm-response kernels (`kernels`), the exact enumeration of the
(storm, placement) measure (`enumeration`), the nominal pair measure with whole-block or
peak-duration depths (`depth_table`), the peak-duration metric and the historic storm patterns
(`patterns`), the prepared-kernels cache (`prepared`), and the selection tables and sampling
designs ([below](#sampling-designs)). The depth-frequency analyzer with its diagnostics and
ceiling predictors, the Poisson-GPD mapping with the arrival-rate calibrator, and the
total-probability assembler have their own page
([Analyzer, rate calibration, assembler](analyzer.md)); the storm scaler follows with the event
samplers.

Every value of the kernels (the prepared state, the collapsed fields, the composed placement sets, the pair depths,
the basin and sub-basin hyetographs, the enumeration ladders, the depth tables and the historic rankings) is built
from IEEE basic operations in a declared loop order, so it is bit for bit the same on Linux as on Windows;
[Determinism](../determinism.md) lists the reduction orders. The prepared state persists in the cache of
[contracts section 23](../contracts.md#23-prepared-kernels-cache-stochasticstranspositionprepared-kernels-13).

Conventions:

- A placement index is the row-major flat index of the shifted position of the watershed's
  anchor cell, as `stochastics.geometry.ValidPlacementRegion` encodes it. The kernels read
  storm data at the shifted watershed cell; the climatology adjustment multiplies at the fixed
  watershed cell and is gathered into the mask weights at preparation.
- A storm's composed placement set is the geometric region's set restricted to the placements
  whose shifted watershed bounding box lies inside the storm footprint; a storm whose
  footprint excludes nothing shares the region's array by reference.
- A pair depth is `multiplier * sum_i(weighted[i] * collapsed_j[local_i]) / weight_sum`, the
  sum sequential in watershed-cell order; a compiled loop evaluates it from a zero accumulator
  per placement, with independent placements on separate threads, bit-identical to the scalar
  kernel and without a products array.
- The enumeration sorts each storm's pairs by (depth, placement), a total order.
- Argument errors raise `ValueError` or `TypeError`; using a kernel before `prepare()` raises
  `RuntimeError`.
- The historic patterns are plain `HistoricStormPattern` records (name, start, step, interval
  token, one float64 series per sub-basin).

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.catalog.blob import load_blob
from stochastics.geometry import rasterize, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import extract_historic_patterns
from stochastics.transposition.prepared import load_prepared, save_prepared

catalog, _, data_valid = load_blob("catalog.stormcat")
watershed = rasterize(watershed_polygon, catalog.grid)
domain = rasterize(domain_polygon, catalog.grid).restrict(data_valid)
region = valid_placements(watershed, domain)
kernels = ResponseKernels(catalog, watershed, region, sub_basins).prepare()
enumeration = TranspositionEnumeration.enumerate(kernels)
save_prepared(kernels, "catalog.prepared.npz", enumeration)
table = TranspositionDepthTable.create(kernels, critical_duration_hours=72.0)
survival = table.survival(threshold, "inclusive")
patterns = extract_historic_patterns(kernels, ["west", "east"], 10)
```

## Response kernels

::: stochastics.transposition.kernels

## Exact enumeration

::: stochastics.transposition.enumeration

## Depth tables

::: stochastics.transposition.depth_table

## Peak-duration metric and historic patterns

::: stochastics.transposition.patterns

## Prepared-kernels cache

Version 1.1 of the cache also stores a prepared `EnumeratedDepthDesign`: `save_prepared(kernels, path, design=design)` prepares the design over the
kernels when needed and stores it with its enumeration, and `load_prepared_bundle` restores the
kernels, the enumeration and the design without enumerating or cutting again. A restored design
reproduces a fresh one's draws bit for bit and is marked restored: it refuses to prepare over
other kernels or after a configuration change, so a stale cache is rebuilt, never reused.

Version 1.2 also stores the analyzer's diagnostic sweep products: `save_prepared(kernels, path, sweep=analyzer.prepare_sweep())` writes the per-storm best
pairs, the point-depth maximum and the overlap diagnostic at the analyzer's alpha level count, and
`load_prepared_bundle` restores them for `StormTranspositionAnalyzer.bind_sweep` after checking
the placement counts and re-evaluating each storm's best pair on the restored kernels. Files of
the earlier versions remain readable.

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.transposition.designs import EnumeratedDepthDesign
from stochastics.transposition.prepared import load_prepared_bundle, save_prepared

save_prepared(kernels, "catalog.prepared.npz", design=EnumeratedDepthDesign(4, 0.4, 0.005),
              sweep=analyzer.prepare_sweep())
bundle = load_prepared_bundle("catalog.prepared.npz", catalog, watershed, region, sub_basins)
design = bundle.design  # prepared over bundle.kernels
analyzer.bind_prepared_kernels(bundle.kernels, domain)
analyzer.bind_sweep(bundle.sweep)  # the diagnostics without a placement sweep
```

::: stochastics.transposition.prepared

`read_prepared_manifest` decodes metadata only, so inspecting a cache does not load
its numerical arrays. It is not an integrity verification. Full restoration checks
the binding and payload records and rejects duplicate ZIP member names and malformed
array records with `ValueError`. See the [qualification guide](../guides/catalog-qualification.md)
for input provenance, independent readers, memory behavior and scientific limits.

## Sampling designs

`stochastics.transposition.selection` and `stochastics.transposition.designs` implement the
selection tables (`TranspositionSelectionTables`) and the sampling designs
(`TranspositionSamplingDesign`, `TranspositionRealizationState`, `UniformTranspositionDesign`,
`EnumeratedDepthStratification`, `EnumeratedDepthDesign`), with realization states filled from the year-block
catalog source ([`stochastics.catalog.bootstrap`](catalog.md#knowledge-uncertainty-sources)); the identity
multiset reproduces the base tables bit for bit. The designs are configuration objects: `prepare`
binds a catalog and its kernels and builds the tables, after which the sampling methods are pure
inversions of caller-supplied uniforms, one uniform per draw, so the caller owns the streams.

Conventions:

- A storm draw is `members[search_cumulative(table, u * table[-1])]`: the first member whose
  cumulative weight strictly exceeds the scaled draw (`numpy.searchsorted(side="right")` on a
  non-decreasing table, clamped to the last member). A placement draw is
  `placements[min(int(u * n), n - 1)]`. Tables are max-normalized running sums, so an
  equal-exposure table is a run of exact integers.
- `UniformTranspositionDesign(K)` stratifies the catalog by source depth
  ([`StormCatalogStratification`](catalog.md#depth-rank-stratification)); K = 1 is classical
  SST. `EnumeratedDepthDesign(K, shallow, deep)` cuts the enumerated pairs at tail-mass targets
  descending geometrically from `shallow` to `deep` (`math.exp`/`math.log` between the anchored
  ends); K = 1 reproduces the uniform design bit for bit (the canary). Its `prepare` refuses
  (`ValueError`) a catalog holding a storm with no valid placement: such a storm lies in no band, so
  its exposure mass would fall to a stratum it does not belong to and the bands would no longer
  condition the catalog's nominal measure. Drop such storms from the catalog first. The
  enumeration and its prepared cache still hold such a storm; only the design refuses it. Both have unit raw weights and no multiplier, so the event loop weights an event
  `pi_s / E_s`.
- `create_realization_state()` is born as the identity realization; `fill_realization_state`
  reweights the tables by a replicate's multiplicities over the fixed strata and rescales the
  masses (`state.tables`, `state.masses`). A stratum whose every member dropped carries exactly
  zero mass and samples through its base table; the residual goes to the last stratum (uniform)
  or stratum 0 (enumerated), or to the nearest stratum with mass when that one is empty.
- The event loop of a run is one
  `MersenneTwister(seed_vector(master, "Storms", R)[r])` and one `"Placements"` stream per
  realization, strata in order, events in order, a storm draw then a placement draw.
- Configuration round-trips through `to_dict` / `TranspositionSamplingDesign.from_dict`, keyed by
  the class name.
- `ParametricTranspositionDesign(parent, depth_units, band_probability_ends)` is parametric SST on
  the [event samplers](sst-events.md): `prepare` builds the peak-duration depth table at the
  parent's critical duration (or uses one from `bind_depth_table`), the
  [`SstStormScaler`](#pattern-scaling-and-the-storm-scaler) and an `SstEventSampler` of the same
  aligned parent/pattern law; the strata are the nonempty bands with their nominal masses, a storm
  and a placement are drawn within the stratum's band, and the multiplier
  (`sample_placed_multiplier(stratum, storm, placement, u)`) is the
  parent quantile of the band's interval over the pair's peak depth, so `uses_multipliers` is True
  and the raw weights are 1. With a `MagnitudeStratification` the strata are its bins and an
  `SstParentSampler` draws parent-first joint batches (the per-event draws then raise
  `NotImplementedError`); a nonzero `pattern_depth_exponent` makes the raw weights the conditional
  pattern ratios. That is `pattern_pairing="rank-band"`; under the default `knn` the magnitude comes first and
  `sample_paired_events` draws its pattern from its donor set (`stochastics.sampling.pattern_pairing`), the per-event
  storm, placement and multiplier draws raising `NotImplementedError`. The realization-state methods raise `NotImplementedError` (catalog and rate
  uncertainty take separately resolved IID samplers).

<!-- snippet: skip needs ResponseKernels bound to a study's storm catalog and basin -->
```python
from stochastics.catalog.bootstrap import StormCatalogSource
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.transposition.designs import EnumeratedDepthDesign

design = EnumeratedDepthDesign(strata_count=4, shallow_tail_mass=0.4, deep_tail_mass=0.005)
design.prepare(catalog, kernels)  # or prepare(catalog, kernels, enumeration) to reuse a sweep
source = StormCatalogSource()
source.initialize(catalog, realizations, derive_seed(seed, "Catalog.Uncertainty"))
for r in range(realizations):
    storms = MersenneTwister(int(seed_vector(seed, "Storms", realizations)[r]))
    placements = MersenneTwister(int(seed_vector(seed, "Placements", realizations)[r]))
    state = design.create_realization_state()
    design.fill_realization_state(state, source.multiplicities(r))
    masses = design.stratum_masses_of(state)
    for s in range(design.stratum_count):
        for e in range(events_per_stratum):
            storm = design.sample_storm(s, storms.next_double(), state)
            placement = design.sample_placement(s, storm, placements.next_double())
            weight = masses[s] / events_per_stratum
```

### Selection tables

::: stochastics.transposition.selection

### Designs

::: stochastics.transposition.designs

## Pattern scaling and the storm scaler

`stochastics.transposition.scaling` implements `RainfallPatternScaling` and `SstStormScaler`: one common
factor `target / peak` (`compute_scale_factor`, no areal reduction factor and no cap) scales a
pattern whose unscaled peak-duration depth is `peak` to a sampled basin-average target, over the
whole pattern (`"entire_pattern"`, which preserves the global peak) or over the critical window
only (`"peak_duration_window"`, which needs whole-step window boundaries and preserves that
window's magnitude). `SstStormScaler.write_event` fills one caller-owned buffer per sub-basin of a
complete partition and a basin-average scratch series and returns the actual global peak of the
scaled series; `evaluate_scaled_peaks` evaluates many pairs through one scratch buffer. Every value
is an IEEE product of the kernels' series, so the scaled series are bit for bit the same on every platform.

::: stochastics.transposition.scaling

## Pattern templates

`stochastics.transposition.templates.PatternTemplates` is the portable storm pattern set: direct entries with a name, a start, a regular step,
a weight, eligible months and one series per sub-basin, in declared depth units, written as one
deterministic `.npz` (contract `stochastics.transposition.pattern-templates` 1.0,
[Data contracts](../contracts.md) Section 24). `from_storm_templates` takes the fixed-basin AORC
templates of `stochastics.gridded.storms` (whose `to_pattern_templates` calls it) and
`from_historic_patterns` the catalog storms of `extract_historic_patterns`. Binding the templates to a
basin model is the model's adapter.

::: stochastics.transposition.templates

## Historic storm selection

`select_historic_storms` chooses significant, diverse historic storms against the catalog's own annual maxima
([Historic storm selection](../technical-reference/historic-storm-selection.md)).

::: stochastics.transposition.storm_selection
