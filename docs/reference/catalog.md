# Storm catalogs

`stochastics.catalog` holds the storm catalog of stochastic storm transposition in pure Python:
the storms (`CatalogStorm`), the immutable catalog that binds them to a grid with its arrival-rate
and exposure model (`StormCatalog`), the catalog blob that stores a catalog in one file
([`stochastics.catalog.blob`](forcing-blob.md)), and the stormhub, GeoPackage, GeoJSON and WKB
readers ([`stochastics.catalog.readers`](catalogs.md)).

`CatalogStorm` and `StormCatalog` hold the storms and their content and rainfall fingerprints, exposure sums,
declared and operative arrival rates, the rate-coherence diagnostic, and the truncations to the top storms. The
interop fixture's pinned fingerprint `74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed` is
reproduced from Python alone, and `validate` reports every error and warning of the validation matrix with
numbers formatted as .NET formats them in the `en-US` culture (shortest round-trip digits, `1E+20` exponents,
`0.###` rounding through 15 significant digits; infinity prints as `∞`).

Conventions:

- A storm's depth block has shape `(steps, rows, columns)` and is stored C-contiguous as
  little-endian float32, so its flat layout is `(t * rows + r) * columns + c`.
  `CatalogStorm` shares a block that already has that layout (do not modify it afterwards), while `make_storm` copies; either way the storm exposes a read-only view.
  The catalog copies its dense grids. Catalogs and storms pickle as their content.
- Footprint rows follow the grid convention (row 0 at the bottom): footprint cell `(r, c)` is grid
  cell `(footprint_row + r, footprint_column + c)`.
- Storm dates are naive datetimes on the catalog's clock; the fingerprint hashes them as .NET ticks
  (`stochastics.identity.dotnet_ticks`; `datetime_from_ticks` converts ticks back, to the microsecond).
- Arrival-rate provenance is a token, `"record_count"`, `"calibrated"` or `"user_specified"`; its
  index in `ARRIVAL_RATE_SOURCES` is its integer code.
- The exposure sum adds `1 / exposure_years` sequentially in catalog order, and every division
  follows IEEE-754 (a zero record length gives an infinite default rate, which `validate` reports).
  [Determinism](../determinism.md) lists the reduction orders.
- Truncation keeps the deepest storms by source depth, ties to the earlier catalog position, in
  catalog order; a declared rate is rescaled by the kept share of the exposure sum.

No module of this package needs a routing model. A model's own adapters build its objects from these and check
that both sides compute the identical fingerprint; an adapter can load a catalog blob straight into the model one
block at a
time through `stochastics.catalog.blob.BlobStream`, so a large catalog is never held twice.

## Bounded catalog inspection

`CatalogReader` reads indexed windows from an immutable STORMCAT file without
building a `StormCatalog`. It verifies the full payload once by default; later
frames read only requested float32 row runs. Every request closes its handles.

<!-- snippet: setup
import shutil
from pathlib import Path
import stochastics
shutil.copyfile(Path(stochastics.__file__).parents[2] / "tests/fixtures/inputs/catalogs/synthetic-forty-storm.stormcat",
                "catalog.stormcat")
-->

```python
from stochastics.catalog import CatalogReader

reader = CatalogReader("catalog.stormcat", depth_units="mm")
metadata = reader.storm_page(offset=0, limit=100)
storm = reader.storm(0)
pixels = reader.frame(0, 0, window=(0, 0, 2, 2))
partial = reader.accumulated(0, through_frame=3, window=(0, 0, 2, 2))
whole_storm = reader.accumulated(0, window=(0, 0, 2, 2))
series = reader.cell_series(0, row=0, column=0)
cell = reader.cell_projection(0, row=0, column=0)
summary = reader.summary(0, window=(0, 0, 2, 2))
display = reader.display_summary(0)  # Whole footprint, bounded working arrays.
sampled = reader.pixels(0, [(0, 0), (storm.rows - 1, storm.columns - 1)],
                        mode="accumulated", frame_index=3)
support = reader.validity(0, window=(0, 0, 2, 2))
```

Windows are footprint-local `(row_start, column_start, row_count, column_count)`;
row zero is the bottom. Interval `i` starts at the naive source date plus
`i * step_hours` and ends one step later. Do not append `Z`, invent UTC, or pad a
71-interval block to a nominal 72-hour identification duration. Units are explicit
caller-declared stored units, without conversion. Accumulations add float32 depths
into float64 totals sequentially in interval order. NaNs propagate; an absent mask
returns `None` and means unknown observation support. Zero depth is not missingness.

`summary` returns `step_mean` (equal-cell spatial mean incremental depth evaluated
by RMC.Numerics), fixed `step_minimum/maximum`, `accumulated_minimum/maximum` over
all inclusive prefix maps, and final `total_minimum/maximum`. The diagnostic mean
describes the footprint/window, not a basin-average hyetograph. Extrema propagate
NaNs. Only one frame and a float64 accumulator are held; large footprints require
bounded windows. Limits apply to cells, scanned intervals and metadata pages.

The additive **display** fields preserve the raw summary above. Use
`display_step_minimum/maximum`, `display_accumulated_minimum/maximum`, and
`display_total_minimum/maximum` for fixed map scales over finite pixels supported
by the explicit validity mask. Each is `None` when no such values exist. Valid
zero rainfall remains dry, with a zero scale; missing pixels never become zero.
Accumulated display fields use raw inclusive prefixes, so a missing interval
makes that cell's subsequent prefix and whole total unavailable. A finite later
increment can still contribute to its own incremental display frame.

`display_step_mean` is the RMC.Numerics equal-cell mean of finite supported
incremental values at each actual interval. `display_step_observed_count` is its
integer pixel denominator for each interval; zero contributors produce NaN mean.
This is an available-data footprint/window diagnostic, not a full-window or basin
mean. Its denominator can change between intervals. `display_support_basis` is
`explicit-validity-mask-and-finite` when a mask exists, otherwise
`finite-only-no-explicit-mask`. Finite-only display permits inspection but does
not establish known observation support. Raw `step_mean` stays NaN-propagating.

`cell_projection(storm_index, row, column)` preserves `cell_series` and returns
`depths` (native float32 array), `accumulated_depths` (inclusive float64 array),
`total_depth` (final raw cumulative value), and separate `observation_valid`
(stored mask boolean or `None` when unknown). It reads each native interval once
and builds all prefixes in source order, instead of rereading every prefix.
Both arrays retain the actual step count. Native missing values propagate into
subsequent cumulative values and total; an invalid observation mask does not
rewrite or hide the native series. The caller applies display support separately.

`display_summary(storm_index)` returns only the nine `display_*` fields described
above over the **whole actual footprint**, even when it exceeds `max_cells`.
Use its fixed extrema for every tile and frame of that storm. The original
`summary` remains a bounded-window operation with its original raw reductions.
The whole display scan holds spatial arrays of at most `max_cells` cells and
timeline arrays of at most `max_steps` intervals. It reads each actual native
pixel once and explicit support once, chunk by chunk; a row wider than the cell
bound is split too. It never materializes a full footprint array or storm cube.
Means follow RMC.Numerics Mean's sequential float64 sum from zero in native
bottom-row-major order, divided by the observed count. The preceding sum seeds
each bounded cumulative sum before any new cells are added, preserving the exact
reduction across chunk boundaries. They match the bounded `summary` display means
over the same full footprint, independently of chunk size. Per-cell cumulative
depths add each source increment to float64 zero in interval order. The explicit
support basis, finite-only exclusion, zeros, missing prefixes and changing
denominators have the same display meanings as above; these products never
establish basin-average forcing or known support when a mask is absent.

`pixels(storm_index, coordinates, *, mode="step", frame_index=None)` returns
`depths` and separate `observation_valid` for an iterable of footprint-local
`(row, column)` integer pairs. Order and duplicates are preserved, with row zero
at the bottom. Empty batches are valid; the batch count cannot exceed `max_cells`.
Booleans, noninteger coordinates and out-of-range cells/intervals are refused.
The return arrays are one-dimensional and have exactly the requested count:

| Mode | Frame argument | Depth values | Temporal bound |
|---|---|---|---|
| `step` | Required actual `frame_index` | Stored float32 bits | One interval |
| `accumulated` | Required inclusive `frame_index` | Sequential float64 sum from zero through that interval | `frame_index + 1` intervals |
| `total` | Omitted or `None` | Sequential float64 sum over all actual intervals | `storm.steps` intervals |

`observation_valid` is a boolean array or `None` when the mask is absent; off-grid
support is false. Support never changes the raw depths. No missing intervals are
filled or restarted. `max_steps` bounds the actual temporal work, including for
an empty request. The method performs no CRS transform, spatial resampling,
unit conversion or weighting: a tile caller supplies its chosen native indices.
A scoped read-only file mapping gathers only those indices, avoiding a large
enclosing rectangle, a scan of unsampled native pixels or per-pixel file opens.
Its full-file virtual address mapping is not a full-file resident copy; only
bounded selected arrays are materialized. Both mapping and checked file handle
close before return and on errors, under the same protected immutable artifact
contract below. Operating-system page reads may include neighbouring bytes.

`verify=False` is only for immutable artifacts whose full integrity the caller
already verified. Header validation cannot prove payload integrity. Cache one
verified reader for repeated requests, or verify once before constructing trusted
readers. Artifacts must remain immutable and protected from modification/replacement.
File identity, size and last-write-time checks reject changes reflected in that
stat signature. Same-size writes within one coarse timestamp tick can be invisible
even without deliberate timestamp preservation; nanosecond stat fields do not
guarantee nanosecond update resolution. These checks do not authenticate mutable
content. Invalidate/reverify a reader when registering a replacement artifact.
Stored fingerprints and format identifiers are unchanged.
Verification checks byte integrity, not rainfall validity: native NaNs remain visible.

::: stochastics.catalog.inspection

## Storms

::: stochastics.catalog.storm

## Catalogs

::: stochastics.catalog.catalog

## Selection weights

`StormCatalog.with_selection_weights` tilts the storm-selection law to
`q_j = a_j s_j / sum(a s)`, keeping every storm's date, field and exposure. The weights are normalized
so that `sum a s = sum a`, so the record-count rate and the rate-coherence diagnostic keep their
unweighted values, and they enter the content fingerprint only when one differs from 1
([Section 9.3](../contracts.md#93-content-fingerprint)). A blob holds no weights: apply them to a
loaded catalog. Methods that assume equal storm probabilities refuse a weighted catalog.

`fit_seasonal_selection_weights` chooses the harmonic weights `log s(d)` whose tilted shares reproduce
the observed basin storms' harmonic moments. The target contains no arrival rate, so fitting `s` and
then calibrating the rate under the weighted law is one exact pass.

A counted or stated rate needs one more step. Keeping the storm rate $`\lambda`$ under the weighted law moves the rate of
basin depths above a threshold $`u`$. `rate_above_threshold(catalog, table, u)` normalizes the weights over the mass above
$`u`$ instead, $`s_u = s \sum a S(u) / \sum a s S(u)`$ with $`S_j(u)`$ the share of storm $`j`$'s placements above $`u`$, and
re-rates the catalog to $`\lambda' = \lambda \sum a s_u / \sum a`$ (`user_specified`). The counted rate of pair depths
above $`u`$, $`\Lambda_D(u) = \lambda \sum_{D \gt u} p`$, is then the same under the exposure and the seasonal laws, so the
seasonal law moves only the timing of the storms above $`u`$. A study sets $`u`$ with `storm_sampling.normalize_above_in`
(default `target_depth_in`). A calibrated rate, solved under the weighted law, and an unweighted catalog are returned
unchanged.

::: stochastics.catalog.seasonal

## Depth-rank stratification

`StormCatalogStratification` orders the storms by
source depth (ascending under `double.CompareTo`, ties by catalog index; `depth_rank_order`) are
cut into K contiguous strata with the remainder in the upper strata, and each stratum's mass is
its exposure-rate share, accumulated in rank order over the exposure sum, the last stratum
absorbing the residual so the masses sum to 1 exactly. The multiset form takes per-storm
multiplicities (the year-block bootstrap): strata sizes count copies, masses weight the rates by
multiplicity over a denominator accumulated in catalog order, zero-multiplicity storms get
stratum `-1`, and a reserve rule keeps every stratum non-empty. The identity multiset reproduces
the catalog form bit for bit. The uniform transposition design
([`stochastics.transposition.designs`](transposition.md#sampling-designs)) samples these strata.

::: stochastics.catalog.stratification

## Knowledge-uncertainty sources

`StormCatalogSource` (the year-block catalog bootstrap) and `PoissonRateSource` (a distribution
of the catalog arrival rate) are the two outer-realization sources of storm-transposition recipes.
`StormCatalogSource(observation_years=...)` resamples the observed years with replacement, the
years without a storm included: the declared `observation_years`, or by default the
`ceil(record_years)` consecutive years from the earliest storm year. A replicate's storm count and
rate scale therefore vary as a complete-year bootstrap's do, and a replicate that draws only empty
years has rate scale 0. Such a replicate is a legitimate realization of rate 0: a design fills its state with
zero mass in every stratum (`stratum_masses_of` all 0), the storm-transposition recipe carries its rows as
weightless (`ZERO_MASS`, weight 0) at `lambda_basin` 0, and assembly reads AEP 0 at every level and no level at
any AEP; a `Predictive` pass counts such a knowledge group as a group of AEP 0. Both pre-draw every realization
serially from one `MersenneTwister` stream: the
consumer seeds are `derive_seed(master_seed, "Catalog.Uncertainty")` and
`derive_seed(master_seed, "PoissonRate.Uncertainty")` (`stochastics.random`). A realization's
multiplicities feed a design's `fill_realization_state`; its rate scale is exactly 1 for the
identity multiset. Configuration round-trips through `to_dict` / `from_dict`; a rate distribution is a `pynumerics.distributions` family.

<!-- snippet: setup
from stochastics.catalog.blob import load_blob
catalog, _, _ = load_blob("catalog.stormcat")
master_seed = 2026
-->

```python
from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from pynumerics.distributions import LnNormal
from stochastics.random import derive_seed

source = StormCatalogSource()
source.initialize(catalog, count=200, seed=derive_seed(master_seed, "Catalog.Uncertainty"))
multiplicities, scale = source.multiplicities(0), source.rate_scale(0)
rates = PoissonRateSource(LnNormal(7.25, 1.5))
rates.initialize(count=200, seed=derive_seed(master_seed, "PoissonRate.Uncertainty"))
```

::: stochastics.catalog.bootstrap

## Observation histories

The observation history binds the explicit observed years behind a catalog's storms (complete,
partial or unobserved, with their source, spatial support and validity evidence) to a
`StormCatalog` (`CatalogObservationYear` and `CatalogObservationHistory`). Every storm window must lie in declared observed support (checked on
.NET ticks, the window end being `StormDate.AddHours(Steps * StepHours)` as .NET 7 and later add
hours); `fingerprint` is the SHA-256 of the history's canonical stream. The rainfall
uncertainty products record it through `observation_history_metadata` (the `sst-observation-history-v1`
record, dates as `{"ticks", "kind"}`) and the complete-year resamplers draw its complete years.

A year starts on the first of the history's start month. `CatalogObservationYear` and `CatalogObservationHistory` built
directly keep the calendar year (`start_month=1`, the fingerprint byte for byte);
`make_observation_history` defaults to the North American water year (`start_month=10`, a year named by the calendar
year it ends in, so water year 2000 runs from 1 October 1999), which keeps a season's storms in one block and the blocks
independent. Any start month may be passed. A start month other than 1 is appended to the fingerprint and recorded in the
metadata; `year_of_ticks` places a storm in the year it starts in, and every year of a history shares one start month.
Partial years carry their `observed_fraction`, which the resamplers' `partial_years="fractional"` policy uses as a
block's weight.

::: stochastics.catalog.observation
