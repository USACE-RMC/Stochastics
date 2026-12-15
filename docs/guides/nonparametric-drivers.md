# Nonparametric drivers

The nonparametric drivers resample an observed record instead of drawing magnitudes from a frequency
curve. They make every sampling decision and write it as an event recipe; the model gathers the record
by the recipe's date indices, routes or simulates, and returns one response per row; the post-processor's
annual-maximum measure turns the responses into a frequency curve. The API is in the
[nonparametric drivers reference](../reference/nonparametric-drivers.md); the chain sampler underneath is
in the [date-index chains reference](../reference/chains.md), and the records in
[Records for date-index chains](chain-records.md).

| Driver | Design, chain column | Chains | Typical record |
|---|---|---|---|
| `generate_inflow_record_events` | `chain-inflow-events`, `chain__primary` | one per event window (month ±1 of the window's anchor month), or one per horizon of whole years (day of year ±15 at every step) | a USGS daily or instantaneous-value inflow record |
| `generate_continuous_met` | `chain-continuous`, `chain__met` | one per horizon of whole calendar years (day of year ±15 at every step) | the AORC basin record (precipitation and temperature at every sub-basin), or gauges aligned with it |

Both write the `nominal-year` weight scope: every row belongs to one synthetic year (`year_id`) and carries
that year's weight `1 / years`.

## What the driver decides, and what the model does

The driver decides the chains: which record dates stand in for each synthetic date. It never sees the
model. The model (or whoever holds the record) does the rest:

1. **Gather.** `source_indices(recipe, event_index)` returns the record indices of the event's chain, composed
   through its record variant when record knowledge uncertainty is on. Gather every series by the same
   indices (`RecordSeries.gather(indices)` or `stochastics.chains.gather(indices, series)`): precipitation at
   every sub-basin, temperature and inflows come from the same record dates, so their spatial and
   cross-variable dependence is the record's own. A daily chain gathers hourly values through
   `refine_indices` or `subdaily_indices`.
2. **Route or simulate.** An event window is routed from `event_start` (the grid's anchor date of the row's
   month). A horizon is simulated continuously from its first row's `event_start` through all its years, the
   model carrying its own state (soil moisture, snow, reservoir pools) across year boundaries. The rows of
   one horizon share one `chain__<role>` value.
3. **Respond.** One value per row: for an event window its peak (or any harvested outcome); for a horizon year
   the maximum over the steps of that year, which `step_year_ids(recipe, event_index)` identifies step by step.
   The responses go back as `stochastics.responses` (any model, any number of targets).
4. **Assemble.** `EventTable.from_recipe(recipe, responses)` joins on `event_index`;
   `from_weight_scope("nominal-year")` is the `AnnualMaximum` measure, which takes each synthetic year's
   maximum over its rows and reads the curve by plotting positions (Weibull by default; Hazen and Gringorten
   on request).

## Configure

<!-- snippet: skip configuration sketch: record and aorc are a study's records (the worked example below runs) -->
```python
from stochastics.recipe.chain_drivers import generate_continuous_met, generate_inflow_record_events

# Event windows over an inflow record: four 30-day windows a year, anchored on the 15th of each month.
recipe = generate_inflow_record_events(
    record, method="knn", years=1000, window_steps=30, months=[3, 4, 5, 6], master_seed=20261022)

# Horizons over the same record: ten horizons of 100 water years each.
recipe = generate_inflow_record_events(
    record, structure="horizons", method="stationary", mean_block_steps=20.0,
    years=1000, horizon_years=100, horizon_start_month=10, master_seed=20261022)

# Continuous met resampling over the AORC basin record, record knowledge uncertainty per realization.
recipe = generate_continuous_met(
    aorc, method="knn", years=500, horizon_years=50, master_seed=20261022,
    mode="FullUncertainty", realizations=100, record_uncertainty=True)
```

| Setting | Meaning | Default |
|---|---|---|
| `method` | `"block"` (`block_steps`), `"stationary"` (`mean_block_steps`; `circular=True` only without season conditioning) or `"knn"` (Lall-Sharma 1/j kernel, `k` neighbours, default ⌊0.5 + √n⌋ per pool) | `"knn"` for the met driver; required for the inflow driver |
| `years` | synthetic years per realization; for horizons a whole number of `horizon_years` | required |
| `window_steps`, `months` | event windows: record steps per window and the months whose anchor date opens a window each year | every month |
| `horizon_years`, `horizon_start_month` | horizons: calendar years per horizon and the month whose first day opens each year (10 for water years) | January |
| `season_window` | which record dates may stand in for a target date | month ±1 (event windows), day of year ±15 (horizons) |
| `features`, `feature_weights`, `series` | for a `RecordSeries`: the kNN features and the series whose validity governs the chain | the record's default features; every series |
| `mode`, `realizations`, `record_uncertainty` | `PointEstimate`; `FullUncertainty` with one record variant per realization; `Predictive` with one variant per horizon or per synthetic year of windows (`ku_group`) | `PointEstimate` |
| `variant_block_steps`, `variant_window` | the year-block bootstrap of the record | 365 days of steps, day of year ±15 |
| `grid` | the model grid: its step divides the record step, its `window_steps` is the chain length in grid steps, its `anchor_year` and `anchor_day_of_month` date the rows | the record step, the chain length, 2001, the 15th |

Each chain is seeded from the `Chain:primary` or `Chain:met` stream and each variant from
`Chain:primary.Variant` or `Chain:met.Variant`; the manifest lists the streams it used. A recipe is
deterministic for its master seed and prefix-consistent: a longer horizon extends a shorter one step for step,
and more years or realizations extend fewer.

## Worked example

A synthetic 20-year daily inflow record stands in for a gauge file (a USGS RDB file read by
`read_nwis_daily` behaves the same way). The toy "model" routes nothing: its response to a window is the
largest flow the window visits, which is enough to show the whole loop.

```python
import numpy as np
from pathlib import Path

from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import from_weight_scope
from stochastics.postprocess.table import EventTable
from stochastics.recipe.chain_drivers import generate_inflow_record_events, source_indices, step_year_ids
from stochastics.records import read_csv_record
from stochastics.responses import ResponseMetadata, RoutedResponses

# 1. A small daily inflow record in a CSV file.
rng = np.random.default_rng(42)
dates = np.arange(np.datetime64("1990-01-01"), np.datetime64("2010-01-01"))
day = (dates - np.datetime64("1990-01-01")).astype(int)
flow = np.exp(3.0 + 0.8 * np.sin(2 * np.pi * (day - 60) / 365.25) + rng.normal(0.0, 0.4, day.size))
lines = ["date,flow"] + [f"{d},{q:.3f}" for d, q in zip(dates, flow)]
lines[1000] = f"{dates[999]},NA"                                    # a missing day: a gap the chains avoid
Path("inflow.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
record = read_csv_record("inflow.csv", step_hours=24, units={"flow": "cfs"}, time_basis="local",
                         record_id="gauge:example")

# 2. The decisions: 200 synthetic years, a 30-day spring window each month from March to June.
recipe = generate_inflow_record_events(record, method="knn", years=200, window_steps=30,
                                       months=[3, 4, 5, 6], master_seed=7)
events = recipe.events()
print(recipe.manifest.design, events.rows, "rows,", recipe.chains.rows, "chains")

# 3. The model: gather the record by each row's chain and harvest the window peak.
peaks = np.empty(events.rows)
for e in range(events.rows):
    window = record.gather(source_indices(recipe, e), names="flow")["flow"]
    peaks[e] = window[step_year_ids(recipe, e) == events["year_id"][e]].max()

metadata = ResponseMetadata(recipe.fingerprint, "toy-model", "", {"inflow": {"units": "cfs", "harvest": "peak"}},
                            "example", "1")
responses = RoutedResponses.from_wide(metadata, {
    "event_index": events["event_index"], "realization_id": events["realization_id"],
    "value__inflow": peaks, "status": np.zeros(events.rows, dtype=np.int8)})

# 4. The frequency curve: each synthetic year's maximum, read by Weibull plotting positions.
table = EventTable.from_recipe(recipe, responses)
curve = assemble(table, from_weight_scope(recipe.manifest.weight_scope), aeps=[0.5, 0.1, 0.02])
print("annual maxima at AEP 0.5, 0.1, 0.02:", np.round(curve.level_at_aep[0], 1))
```

The recipe holds 800 rows (four windows in each of 200 years) and 800 chains; `year_id` names each row's
year and every row weighs 1/200. Writing it with `stochastics.recipe.parquet.write_recipe` gives a directory
any model can read; the toy model above is where a real model would take the gathered series and route them.

## Gather the forcing

`stochastics.apply.chains` turns the decisions into the values a model runs on. `chain_groups` lists the runs: one
per horizon, holding its synthetic years in order, or one per event window. `gather_chain` reads every series of
the record at the group's chain dates, composed through the record variant, and checks first that the record is the
one the recipe was decided on (its calendar, validity and kNN features against the recipe's record fingerprint).
Every series and every sub-basin column is read at the same dates, so the forcing of all sites stays coherent.

```python
import numpy as np

from stochastics.apply.chains import chain_groups, gather_chain
from stochastics.recipe.chain_drivers import generate_continuous_met
from stochastics.records import RecordSeries

# Eight years of daily precipitation at two sub-basins (one two-dimensional series) and a temperature.
rng = np.random.default_rng(3)
days = 630822816000000000 + np.arange(2922, dtype=np.int64) * 864000000000      # 2000-01-01 onward
wet = rng.random(days.size) < 0.3
rain = np.column_stack([np.where(wet, rng.gamma(0.7, 8.0, days.size), 0.0) for _ in range(2)])
temperature = 12.0 + 10.0 * np.sin(2 * np.pi * np.arange(days.size) / 365.25 - 1.7)
record = RecordSeries(days, 24.0, {"precipitation": rain, "temperature": temperature},
                      {"precipitation": "mm", "temperature": "degC"}, columns={"precipitation": ("north", "south")},
                      record_id="example:met", default_features=("temperature",))

recipe = generate_continuous_met(record, years=6, horizon_years=3, master_seed=5)
for group in chain_groups(recipe):
    window = gather_chain(recipe, record, group)
    same = all(np.array_equal(window.values[name], record[name][window.source_indices]) for name in record.names)
    print(f"chain {group.chain_id}: years {group.year_ids.tolist()}, {window.steps} days, "
          f"north {window.series('precipitation', 'north').sum():.1f} mm, gathered as indexed: {same}")
```

```text
chain 0: years [0, 1, 2], 1095 days, north 1929.6 mm, gathered as indexed: True
chain 1: years [3, 4, 5], 1095 days, north 2165.7 mm, gathered as indexed: True
```

The window carries its start (`start_ticks`, the first row's `event_start`), its step and the synthetic year of
every step (`year_ids`). With `fine_record=` an hourly record of the same series is read at the hours of the
resampled days, so a daily chain drives an hourly model; the recipe's grid step must then be the hourly one.

## Route through a model

A model binds each gathered window to its own run: sub-basin precipitation and evapotranspiration as explicit
forcing arrays, temperature through its meteorologic methods, and source inflows as their inflow series. It
routes every group, continuously through a horizon's years, and returns each row's maximum per target over its
synthetic year as `RoutedResponses`, which `EventTable.from_recipe` and `assemble` turn into the annual-maximum
curve. Any model reads the same windows.

## Interpret

- **Event windows** approximate the annual maximum by the largest of a year's windows. Choose the months and
  window length to cover the season that produces floods; a window cannot see antecedent conditions outside
  itself, and the year's windows are drawn independently of each other.
- **Horizons** keep the sequence: dry and wet years, carry-over storage and snowpack evolve as the record
  shows them, so the annual maximum comes from a continuous simulation. The longer the horizon, the fewer
  restarts of the model's state.
- **Record knowledge uncertainty** resamples whole years of the record (with day-of-year alignment): each
  realization sees a different record of the same length, so the spread of the realization curves reflects how
  much a different sample of history would change the answer. It is not uncertainty about years the record
  never saw.
- The resampled record can only reproduce values the record holds: a nonparametric driver does not
  extrapolate. Annual exceedance probabilities rarer than about one over the record length come from
  recombination of observed days, not from new extremes.

## Refusals

Every refusal is a `ValueError` or `TypeError` naming the argument: a method without its setting (`block`
without `block_steps`) or with another method's setting; kNN on a record without features; event-window
settings with horizons or the reverse; a `years` that is not a whole number of horizons; a record step that
does not divide a day for horizons; `record_uncertainty` in `PointEstimate`, `Predictive` without it, or a record
without a `record_id`; a record shorter than one variant block; a grid whose step does not divide the record
step or whose window differs from the chain; and any season pool the chains visit that holds no usable start
(the message names the month or day of year and what its pool lacks; widen the window, shorten the block or
lengthen the record).

## Limits

- The drivers decide and `stochastics.apply.chains` gathers; the continuous run, the model's carry-over state
  across years and the extraction of each year's outcome belong to the model. Peaks-over-threshold responses have no assembly here yet: the `nominal-year`
  scope reads one maximum per year.
- Every horizon starts at the grid's anchor year; the model's state at the start of a horizon is its own
  initialization (a spin-up year discarded by the model is outside the recipe).
- Rows of event windows within a year are independent draws; they are not a sequence.
- Chains are stored whole in the recipe's chain table: a 100-year daily horizon is 36,525 indices, and a
  record variant holds one index per record step.
