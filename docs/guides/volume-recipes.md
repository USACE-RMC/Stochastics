# Volume-frequency recipes

A volume-frequency recipe holds every sampling decision of the flow-based stochastic simulation (Mode 1) before
anything is routed: for each event the stratified non-exceedance probability and its weight, whether the event is
frequent enough to skip, the month and the calendar date the event window starts on, which inflow hydrograph
pattern is used, the target mean flow over the critical duration, and the factor that scales the pattern to that
target. A model that holds the hydrograph patterns (HEC-HMS, HEC-RAS, or your own) applies the
factor and routes; it never draws a random number of its own for these decisions.

The generator is `stochastics.recipe.volume.generate_volume_frequency`. It reproduces the reference
`VolumeFrequencySimulation` draws bit for bit (see the [technical reference](../reference/volume-recipes.md)).

## What you need

| Input | What it is |
|---|---|
| A frequency curve | `stochastics.frequency.curve.FrequencyCurve` of the maximum **average flow** (cfs or m3/s) or **volume** (acre-feet or cubic metres) over the critical duration, in the model's unit system, at the critical duration. Certain, or uncertain with an estimated or imported ensemble; in the knowledge modes also a `TabularFrequencyCurve` (see Knowledge uncertainty). |
| A magnitude stratification | `MagnitudeStratification`: AEP range, bin count, scale (`normal`, `gumbel`, `uniform`, `log10_uniform`), within-bin rule (`uniform_in_variate`, `uniform_in_probability`, `midpoint`, `importance_weighted`) and an optional skip AEP. |
| A routing grid | `GridDeclaration`: time step, window steps, critical duration, anchor day of month and unit system. |
| Hydrograph pattern summaries | One row per pattern on that grid, produced by `stochastics.hydrograph_preparation` from your raw hydrographs (or exported by the model). |
| A unit table | One `source` row: the primary source the hydrographs feed (`primary_source_units(name)`). |
| Seasonality | Twelve monthly weights, January first. |
| A master seed and events per bin | The run's seed in `[0, 2**31)`; the events drawn in each bin. |

## Prepare the hydrograph patterns

Each pattern is either a direct flow series or a date window over a base record (by default the primary source's
inflow record). Preparation resamples each pattern onto the routing grid by linear interpolation (a direct
pattern's first sample, or a window entry's window start, is step zero; grid times before a window entry's first
extracted sample hold that sample, and values after the last sample hold the last value), finds the
critical-duration window with the largest volume (ties go to the earliest window), and builds the monthly sampling
pools from the weights and eligible months.

A missing flow (NaN) the preparation reads is refused, because the interpolation would read
it as zero: anywhere in a direct series, and among the base-record samples stamped inside a window entry's window (a
gap elsewhere in a long record is accepted). A pattern with ordinates at or after the window end
(`window_steps × time_step_hours` from its first sample or window start) loses them; `preparation.warnings` lists
each such pattern.

```python
import numpy as np
from stochastics.hydrograph_preparation import (
    FlowSeries, HydrographEntry, prepare_hydrograph_patterns, primary_source_units)
from stochastics.recipe import GridDeclaration

grid = GridDeclaration(time_step_hours=1.0, window_steps=6, critical_duration_hours=2.0)
entries = [
    HydrographEntry("spring_flood", series=FlowSeries.regular(0, 1.0, [100.0, 400.0, 900.0, 700.0, 300.0, 150.0])),
    HydrographEntry("summer_storm", series=FlowSeries.regular(0, 0.5, [50.0, 800.0, 1200.0, 600.0, 200.0]),
                    weight=0.5, eligible_months=[m in (6, 7, 8, 9) for m in range(1, 13)]),
]
preparation = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=6, critical_duration_hours=2.0)
patterns = preparation.to_prepared(grid, primary_source_units("Inflow"))
print(patterns.summary["peak_value"])       # peak-window mean flows: [800. 700.]
print(patterns.summary["peak_start_step"])  # [2 1]
```

A pattern with a zero weight is prepared but never sampled; leave it out of the set
before summarizing, because a summary row needs a positive weight.

## Generate the recipe

```python
from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import Gumbel
from stochastics.recipe.volume import generate_volume_frequency
from stochastics.sampling.stratify import MagnitudeStratification

curve = FrequencyCurve.from_distribution(Gumbel(1500.0, 400.0), "AverageFlow", "USCustomary", 2.0)
recipe = generate_volume_frequency(
    curve=curve,
    magnitude=MagnitudeStratification(1e-4, 0.99, 10, "normal", "uniform_in_variate", 0.5),
    grid=grid, patterns=patterns.summary, units=patterns.units,
    events_per_bin=20, master_seed=20261022,
    seasonality=[0.5, 0.8, 2.5, 3.0, 2.0, 1.2, 0.6, 0.3, 0.5, 0.9, 0.7, 0.5],
    scaling_mode="entire_pattern",
)
events = recipe.events()
print(events.rows)                          # 200 events: 10 bins of 20
print(events["status"][:5])                 # 1 marks a skipped (non-exceeding) event
```

Each event row carries `nonexceedance`, `weight`, `stratum_id`, `month`, `event_start` (.NET ticks of the anchor
date), `magnitude` (the curve quantile), `areal_factor` (always 1 in Mode 1), `target` (the mean flow over the
critical duration), `pattern_id` and `scale_factor`.

For a **volume** curve, the target is the volume divided by the critical duration and the storage of one
flow-hour: `target = V / (D_c * k_unit)` with `k_unit = 3600 / 43560` acre-feet per cfs-hour or 3600 cubic metres
per m3/s-hour (`storage_per_flow_hour`).

## Apply a recipe event

```python
from stochastics.apply.hydrograph import write_volume_event

routed = int(np.flatnonzero(events["status"] == 0)[0])
inflow = np.empty(grid.window_steps)
write_volume_event(recipe, routed, patterns, inflow)
```

`write_volume_event` refuses skipped events and any recipe whose grid, unit table or pattern table differ from the
prepared patterns. `scaling_mode="peak_duration_window"` scales only the peak critical-duration window and keeps
the other ordinates; the factor itself is the same in both modes.

To route the event in HEC-HMS, write the inflow as the flow gage of the model's source element:
`stochastics.exports.dss.write_flow_series(path, window_start=<the row's event_start>, values=inflow[None, :],
locations=["Inflow"], value_unit=<the grid's flow unit>, interval_hours=grid.time_step_hours)` writes an `INST-VAL`
`FLOW` record (each step's value at the step's start, HEC-HMS's own convention for flow gages), and
`stochastics.exports.hms_gage.write_gage_file` the gage file naming it, over the window
`flow_series_window(...)` gives ([DSS export](../reference/exports-dss.md#flow-series)). The source element reads
it through `Flow Method: GAGE_FLOW` and `Flow Gage: Inflow`.

## Save and reopen

```python
import tempfile
from stochastics.recipe.parquet import read_recipe, write_recipe

with tempfile.TemporaryDirectory() as folder:
    write_recipe(folder + "/recipe", recipe)
    assert read_recipe(folder + "/recipe").fingerprint == recipe.fingerprint
```

## Knowledge uncertainty

`mode="FullUncertainty"` (with `realizations=R`) draws one knowledge-uncertainty realization per outer draw and a
fresh event set inside each, as a full-uncertainty run does; `mode="Predictive"` resolves every source
per event in one pass. The knowledge sources are an uncertain frequency curve (its served ensemble rows become the
`curve_row` values), a `SeasonalitySource` (`WilsonScore` or `Dirichlet`), and the model's realization-cadence
percentile and row slots (starting-pool curves, reservoir fragility, parameter ensembles). In `PointEstimate` an
uncertain curve contributes its tabulated mean curve, as a point estimate does.

The knowledge modes also take a tabular average-flow or volume curve (`TabularFrequencyCurve`, an uncertain table
whose nodes carry distributions). The model declares it as the realization-cadence percentile slot `FrequencyCurve`
(the reference driver declares it last; a holder's adapter exports the slot table
and the curve). Each knowledge draw's curve is the table sampled co-monotonically at its `pct__FrequencyCurve` value,
and its quantiles convert to the target mean flow as a parametric curve's do. The recipe keeps `curve_row` at -1 and
identifies the table by its `content_hash()` alone (no ensemble digest). Because the slot is named after the curve's
epistemic consumer, declaring it changes no other Latin-hypercube column. A `PointEstimate` recipe does not take a tabular curve.

## Model-held random slots

Pass the model's slot declaration (`RandomSlotTable` or `RandomSlotsDocument`). Event-cadence uniform slots (for
example the starting-pool uniforms `StartingPool:{token}`, or the shared `StartingPools` group when pools are
comonotonic) and seed slots (`ReservoirUncertainty:{token}`) get one value per event from the stream of their own
name. Realization-cadence percentile and row slots need a knowledge-uncertainty mode; in `Predictive` they are
supplied per event only to a model whose declaration sets `per_event_seam`.

## Refusals

The generator raises `ValueError` or `TypeError` naming the input for: a precipitation-depth curve, a stored point
table, or a tabular curve in `PointEstimate` (use the rainfall-frequency generator or a `FrequencyCurve`); a tabular
curve without the declared `FrequencyCurve` percentile slot, or that slot without a tabular curve; a curve whose units or
duration differ from the grid; an unestimated uncertain curve; a pattern table that is not hydrograph summaries in
the grid's flow unit; a unit table that is not one source row; a month with positive seasonality that no pattern
serves; a realization count outside `FullUncertainty`; a knowledge source in `PointEstimate`; a slot stream that
collides with `Magnitude`, `Seasonality` or `Patterns`; and a `Predictive` recipe with realization-cadence slots
but no declared `per_event_seam` (`RecipeValidationError`, code `cadence-seam`).

## The tail bin

A stratification with `tail_bin` set (built by `MagnitudeStratification.with_tail_bin`) draws its last bin over
its full mass, as in the [rainfall recipes](rainfall-recipes.md#the-tail-bin); the volume generator records the
flag in `configuration.magnitude`, refuses it with a tabulated point curve, and
A holder's adapter exports it.

## Limits

Secondary sources (copula-linked or resampled records) are not generated by this function; the recipe carries the
primary source's decisions only. The hydrograph apply kernel writes the primary source's inflows; materializing
secondaries is a separate step.
