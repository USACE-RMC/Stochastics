# Rainfall-frequency event recipes

An expected precipitation curve is prepared once as the inverse of E[F(x)].
Ordinary stratified sampling then interpolates that stored Numerics empirical
distribution; routing does not sample parameter ensembles. The optional
`frequency_point_mean_document` manifest input saves exact original AEP/depth
nodes under `stochastics.recipe.stored-point-mean` 1.0, including source/table
identities and transforms. Read it with `StoredPointMean.from_document` after
`read_recipe`; historical recipes with only source digests remain valid.

`stochastics.apply.frequency.frequency_magnitudes` applies the shared Numerics
inverse CDF without drawing a stream. `validate_frequency_decisions` checks
supplied magnitudes and skip decisions against the bound source. A self-consistent
edited depth/target/scale cannot replace the source's quantile. Tables must cover
every routed probability even when their interpolation holds end nodes. A skipped
event is never routed, so its probability needs no table coverage: it takes the
table's end node
(`frequency_magnitudes(curve, probabilities, skipped=flags)`).

Each probability must lie in its stratum: within the declared bin bounds, or within
the range the bin's sampler reaches, its draws at `u = 0` and `u = 1 - 2**-53`. On
the normal scale `cdf(ppf(bound))` does not round-trip, so an edge draw can land a
few ulps outside the declared bounds while being the sampler's own result; anything
beyond the reachable range, even by one ulp, is refused.

Native uncertain magnitude tables use a distinct `StoredPointMedian` table and
`frequency_point_table` document (`stochastics.recipe.stored-point-table` 1.0).
Its statistic is explicitly `co-monotonic-median`; it makes no expected E[F]
claim. It preserves native nonexceedance nodes without reconstructing source AEPs.

The point-estimate generator decides the probability, event weight, month, storm pattern,
areal factor and scale factor before routing. A data holder supplies storm depths already
prepared on the routing grid and the model's random-slot declarations. A consumer applies
the recipe values without deriving seeds or drawing new random numbers.

This example has one subbasin and one prepared four-step storm grid. Index 0 is the event's
start instant and stays dry (the period-ending frame); the two-hour maximum, over
the steps ending one and two hours after the start, is two inches. The certain basin-average
depth curve needs no additional areal reduction.

```python
import numpy as np
from stochastics.apply import write_rainfall_event
from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import Uniform
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.sampling.stratify import MagnitudeStratification

grid = GridDeclaration(time_step_hours=1.0, window_steps=4, critical_duration_hours=2.0)
units = ForcingUnitTable({
    "unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"],
    "area": [10.0], "area_fraction": [1.0], "declared_order": [0],
    "geometry": [None], "crs": [None],
})
patterns = PreparedStormPatterns(
    grid, units, [[[0.0, 1.0, 1.0, 0.0]]], pattern_keys=["pulse"],
    weights=[1.0], eligible_months=[[True] * 12],
)
recipe = generate_rainfall_frequency(
    curve=FrequencyCurve.from_distribution(
        Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0),
    magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"),
    grid=grid, patterns=patterns.summary, units=units,
    events_per_bin=2, master_seed=12345, seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
)
rainfall = np.empty((1, 4), dtype=np.float64)
write_rainfall_event(recipe, 0, patterns, rainfall)
assert rainfall.tolist() == [[0.0, 6.5, 6.5, 0.0]]
```

`recipe.events()` contains four rows. Their depths are 13, 13, 17 and 17 inches;
each has weight 0.25 and a June anchor. This synthetic example demonstrates the
contract; it is not a calibrated precipitation-frequency analysis.

## Preparing storm patterns from raw records

The patterns above were written by hand on the routing grid. Observed or design storms usually arrive as depth series
per sub-basin on their own time steps; `stochastics.pattern_preparation` resamples them onto the routing grid, finds
each storm's peak critical-duration window and its month, and hands the result to `PreparedStormPatterns`:

```python
import numpy as np
from stochastics.pattern_preparation import DepthSeries, PatternEntry, prepare_storm_patterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration

start = 630_822_816_000_000_000                          # 2000-01-01 00:00 in .NET ticks
upper = DepthSeries.regular(start, 0.25, np.r_[np.zeros(40), np.full(48, 0.1), np.zeros(200)])  # 15-minute steps
lower = DepthSeries.regular(start, 1.0, np.r_[np.zeros(10), np.linspace(0.1, 0.6, 12), np.zeros(50)])  # hourly
storm = PatternEntry("january-storm", series={"Upper": upper, "Lower": lower})

prepared = prepare_storm_patterns([storm], [("Upper", 30.0), ("Lower", 10.0)], time_step_hours=1.0,
                                  window_steps=72, critical_duration_hours=6.0)
grid = GridDeclaration(time_step_hours=1.0, window_steps=72, critical_duration_hours=6.0)
units = ForcingUnitTable({"unit_id": ["upper", "lower"], "name": ["Upper", "Lower"], "kind": ["subbasin"] * 2,
                          "area": [30.0, 10.0], "area_fraction": [0.75, 0.25], "declared_order": [0, 1],
                          "geometry": [None] * 2, "crs": [None] * 2})
patterns = prepared.to_prepared(grid, units)              # a PreparedStormPatterns, ready for a recipe
print(patterns.values.shape)                              # (patterns, sub-basins, window steps)
```

The sub-basins and their areas are given in declared order and must match the unit table. Window entries (a
pattern cut from a long base record) take `base_records`; the refusals are listed on
[Storm-pattern preparation](../reference/pattern-preparation.md).

## Supported decisions and identity

- All four `MagnitudeStratification` rules use the existing shared Numerics sampler.
  Weights remain attached to skipped events. Skipping does not shift later draws.
- `entire_pattern` scales every ordinate; `peak_duration_window` scales only the
  basin-average critical-duration window, leaving the remaining ordinates unchanged.
  Unit contributions and peak ties follow declared unit and step order.
- A point-depth curve requires an explicit `ArealReductionFactor`; a basin-average
  curve refuses an extra factor. Curve quantity, units and duration must match the grid.
- Season weights and each eligible pattern pool are normalized in declared order.
  A positive-probability month with no eligible pattern is an error.
- Event-cadence `uniform` and `seed` slots use the exact names the model declares.
  Grouped uniforms share a stream but keep separate columns. Group names cannot
  alias individual slots or the forcing streams. The model owns deterministic
  inversion/application of those supplied values.
- The manifest records the seed layout, sampling configuration, frequency-curve,
  pattern, unit and slot fingerprints, and the actual Numerics assembly version/hash.
  Pass the holder's `model_configuration_hash` to bind a persisted recipe to a routing
  configuration; the native replay adapter requires it and checks it independently.
  The native legacy capture label `consumer-tables` maps to recipe `stochastics-single-pass-v1`:
  one pre-drawn stream per consumer, in event order.

Prepared arrays are privately copied into immutable storage. Their content hash covers
the grid, unit table and little-endian float64 values in unit/step order. Materialization
checks these identities before writing the caller's buffer. It never silently resamples,
renames a binding, changes units, shifts a clock or regenerates a decision.

## Knowledge uncertainty: Predictive and FullUncertainty

The generator also emits the driver's two knowledge-uncertainty modes. `mode="FullUncertainty"` with
`realizations=R` draws one knowledge value per realization and every realization's events from its own
generators (the `stochastics-full-uncertainty-v1` layout: the stream's seed vector seeds one Mersenne Twister per
realization, drawn in event order; event seeds are `Next(1, int.MaxValue)` draws of that generator).
`mode="Predictive"` draws one knowledge value per event: the events carry `curve_row`, their monthly PMF,
their slot values and `ku_group` (the event index), and the natural variability is drawn as in a
point-estimate pass.

| Knowledge source | Input | Recipe values |
|---|---|---|
| Stored frequency-curve ensemble | an estimated uncertain `FrequencyCurve` | `curve_row`, the realization curve's magnitudes; `inputs.frequency_curve_content_hash` (the curve's `content_hash()`) and `inputs.frequency_ensemble_sha256` (the stored ensemble's digest) |
| Uncertain frequency table | a `TabularFrequencyCurve` and the model's declared `FrequencyCurve` percentile slot (epistemic consumer `FrequencyCurve`) | `pct__FrequencyCurve`, the table sampled co-monotonically at that percentile and its magnitudes; `curve_row` -1; `inputs.frequency_curve_content_hash` (the table's `content_hash()`), no ensemble digest |
| Areal reduction | `areal_reduction_uncertainty`, an `ArealReductionSource` (consumer `ArealReduction`) | `areal_factor` at the critical duration |
| Seasonality | `seasonality_uncertainty`, a Wilson-score or Dirichlet `SeasonalitySource` | `seasonality` (normalized), the months it draws |
| Starting pools, fragility, junction curves | the model's percentile slots | `pct__<slot>` |
| Pool curve ensembles, parameter ensembles | the model's row slots | `row__<slot>` |

A `Predictive` recipe carries realization-cadence slots per event only for a model whose random-slots
declaration sets `per_event_seam` (pass the `RandomSlotsDocument`, or `per_event_seam=True`); otherwise the
generator refuses with code `cadence-seam`.

The recipe identifies an uncertain curve by the curve's own `content_hash()` and its stored ensemble's digest; a
A holder that keeps the curve computes the same two values from it, so no identity needs to be passed in.

A tabular frequency curve (`TabularFrequencyCurve`, an uncertain table whose nodes carry distributions) enters a
`FullUncertainty` or `Predictive` recipe through the model's realization-cadence percentile slot `FrequencyCurve`,
which the model declares last whenever its curve is tabular in a knowledge mode
(a holder's adapter exports that slot table and the curve). The slot name is the
curve's consumer name in the epistemic design, so declaring it changes no Latin-hypercube column. Each knowledge
draw's table is the co-monotonic sample at its `pct__FrequencyCurve` value (in `realizations.parquet` in
`FullUncertainty`, on the events in `Predictive`); `curve_row` stays -1 and the curve is identified by its content
hash alone. A tabular curve without the declared slot, and the slot without a tabular curve, are refused. A `PointEstimate` recipe takes the
table's `StoredPointMedian` instead.

A `FullUncertainty` assembly evaluates every realization's level curve on one common level grid per recording
target. When the holder auto-ranges those grids, they come from a scoping pass of routed events that a replay
never repeats, so the recipe must carry them: pass `level_grids` (one `{"target": ..., "levels": ...}` entry per
target, in the holder's target order) and the generator records them as the manifest's `assembly.level_grids`.
Recipes captured from a model's own run carry the block already. A holder
with fixed grid bounds needs no block.

## Cloud compute

A cloud-compute run decides the whole recipe once: the planner generates it with `generate_rainfall_frequency` at
one master seed, in any of the three modes, writes it and cuts it into slices
(`stochastics.recipe.slices.write_slices`); each event job reads its row with `read_job` and the recipe's side
tables (`read_recipe(..., events=False)`), materializes it with `write_rainfall_event` and routes it, and the
fan-in joins every job's responses with the planner's recipe. A planned run is the whole run bit for bit, so it
replays in a model exactly as the whole run does (contracts Section 30.10; the guide *Recipes in cloud
compute*). `magnitude_events_per_realization(magnitude, events_per_bin)` gives the job count of one realization
before the plan runs.

## The tail bin

The exhaustive last bin of the stratification weighs all the mass rarer than `min_aep`, but the within-bin rules
draw inside the bin's bounds, so a curve read inside the last bin or beyond `min_aep` is biased (it reads 0 at
`min_aep`). A stratification with `tail_bin` set draws its last bin over its full mass, uniformly in probability up
to one with equal weights, and `MagnitudeStratification.with_tail_bin` places the tail's inner edge at the rarest
AEP the interior bins should reach, at the same bin count and event count:

```python
from stochastics.sampling.stratify import MagnitudeStratification

strata = MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", "uniform_in_probability")
strata.initialize()
edge = strata.stratification_bins[-1]
probabilities, weights = strata.sample_bin(19, [0.25, 0.75])
print(f"min_aep {strata.min_aep:.6g}, inner edge {1 - edge.lower_bound:.6g}")
print(bool(probabilities[1] > edge.upper_bound), bool(weights[0] == weights[1]))
```

```text
min_aep 3.49977e-09, inner edge 1e-08
True True
```

The recipe records `tail_bin` in `configuration.magnitude`; everything else (the strata table, every other bin's
draws) is what the same stratification without the flag gives. A model holder binds the stratification at the
extended `min_aep`, and a holder's adapter exports
it with the flag; the replay admits the last bin's probabilities up to one. The curve must be defined to AEP 0: a
`StoredPointMean`, a `StoredPointMedian`, a tabular curve and an empirical parent are refused. The
[technical reference](../technical-reference/magnitude-stratification.md) gives the exact reads.

## Explicit limits

`PointEstimate` takes a certain frequency curve, an explicit `StoredPointMean` or a `StoredPointMedian`; the
knowledge modes take the curve itself (certain, estimated uncertain, or tabular with its declared `FrequencyCurve`
slot). Every mode needs subbasin
prepared depths and zero antecedent offset. Secondary/date-index chains, pool rain and the group-balanced
`Predictive` layout of the storm-transposition generators are not provided. A model may support
additional inputs that this generator does not yet emit. Raw record preparation remains the data holder's job.

A model adapter preserves certain empirical parents through this existing
shared Numerics representation: exact probability/value nodes, both transforms
and extrapolation metadata participate in curve identity. It does not invent
source AEP provenance that the native holder does not retain.

A sampled empirical probability outside its table support is refused. No extrapolation
or tail fit is invented. A model-slot uniform of exactly zero from MT is refused by the
recipe's open-interval contract, without clamping or redrawing. Invalid scaling or
overflow is an error; a caller must discard its output buffer after any write failure.
Skipped events cannot be materialized as zero rainfall. Recipe generation and application
do not by themselves run a model or qualify a watershed.

## Native evidence

The committed fixtures under `tests/recipe/data/` are captures from the original native
rainfall-frequency driver: eight within-bin/scaling combinations and independent versus
comonotonic reservoir slots. Tests compare float64 bits for probabilities, weights,
magnitudes, factors and every routed forcing ordinate, plus exact month, pattern, status,
calendar and seed arrays. Fixture provenance and digests are in the accompanying README.


## Stored point means

A model holder may export a `StoredPointMean` for an uncertain native frequency
curve whose mean is already stored. Supply that object as `curve`; keep the source
uncertain configuration unchanged. This representation carries exact original AEP
and mean nodes, depth units/basis/duration, the source canonical content hash and
stored ensemble digest. It cannot estimate or draw an uncertainty realization.

`manifest.inputs.frequency_point_mean` records `representation`,
`source_is_uncertain`, `source_content_hash`, `source_ensemble_sha256`, `table_sha256`
and interpolation settings. The combined `frequency_curve_content_hash` binds all
those identities and descriptors. The table digest hashes little-endian binary64
AEP nodes followed by mean values, in declared order. Shared Numerics supplies
normal-Z probability interpolation with untransformed depths and held end nodes;
the generator refuses draws outside table support. Existing certain-curve manifests
are unchanged. The checked binder verifies this provenance again before
routing, including mean/ensemble edits that its configuration hash alone excludes.
