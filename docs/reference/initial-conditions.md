# Initial conditions

The formulation, its assumptions and the verification record are on the technical reference page
[Initial-condition resampling window](../technical-reference/initial-condition-window.md); the recipe contract is
[Section 30.11](../contracts.md#3011-coherent-event-dates-and-record-read-initial-conditions).

<!-- snippet: skip needs a study's state record, recipe and storm catalog -->
```python
from stochastics.recipe.initial_conditions import add_initial_conditions
from stochastics.recipe.seasonal_window import derive_seasonal_kernel_window
from stochastics.recipe.ic_diagnostics import antecedent_dependence_test, cross_validate_window
from stochastics.records.states import read_state_record

record = read_state_record("study.state-record.csv")
window = derive_seasonal_kernel_window(record)            # w(d), recorded in the recipe
warm = add_initial_conditions(recipe, catalog, record, window=window)   # mode="seasonal-kernel", the default
arm = add_initial_conditions(recipe, catalog, record, mode="date")      # the fixed +-14-day arm
checks = cross_validate_window(record, window=window)     # leave-one-year-out cross-validation, a report
test = antecedent_dependence_test(dates, depths, record)  # storm-antecedent dependence, a report
```

`scripts/ic_window/run_ic_window.py` runs A, B and D on a state record and a catalog blob in one command and writes
the w(d) table, the cross-validation table and curves, the dependence result, the window block and a summary.

## One water year per synthetic year

<!-- snippet: skip needs a study's state record, recipe and storm catalog -->
```python
from stochastics.recipe.sst import lay_poisson_years

laid = lay_poisson_years(recipe, arrival_rate=rate)       # Y = round(N / rate) years, multinomial counts
warm = add_initial_conditions(laid, catalog, record, per_year=True)
```

Each synthetic year draws one record water year and every event of the year reads its state there, each storm
keeping its seasonal offset, so a dry year stays dry for all its storms. The record water years are drawn in
ascending order. On a recipe laid over water-year-coupled arrival years, the recorded synthetic water-year hash must
match the years drawn here, or the recipe is refused (lay the years again from this record's water years). With a
state pool, an event with no pool day in its window falls back to the nearest pool day anchored in its own water
year, and a water year with no such pool day is refused. The rule is stated in
[Section 30.11](../contracts.md#3011-coherent-event-dates-and-record-read-initial-conditions).

## Rainfall-frequency event dates

A rainfall-frequency recipe runs each event on a nominal calendar: its month comes from the seasonality, and its
window starts on the anchor date of that month. A model with column snow needs a day of the year, so the generator
can give each event a date: the month it already draws, and a day drawn uniformly within that month on its own stream
(`EventDate.Day`), on the anchor year (2001, which has no 29 February; a leap anchor year is refused). Without the option every recipe is unchanged
byte for byte.

<!-- snippet: skip needs a study's frequency curve, patterns and state record -->
```python
from stochastics.recipe.rainfall import generate_rainfall_frequency

dated = generate_rainfall_frequency(..., event_dates=True)    # driver_date = event_start, driver_source 0
warm = add_initial_conditions(dated, None, record)             # D' around each event date, as for storms
```

The event dates then serve as the driver dates of the initial conditions, exactly as storm dates do for storm
transposition. For shared record years, apply `lay_cells` to the dated recipe first. Then call
`add_initial_conditions(laid, None, record, per_year=True)` to restrict each draw to its assigned water year.
Without a cell layout, rainfall frequency reads states per event. Depth-weighted state pools still require SST.

## Temperature at the event date

A model that melts snow reads air temperature. Beside the storm's co-transposed daily mean
(`stochastics.recipe.temperature.with_temperature`), a recipe can declare that each event reads the model's own
temperature record (the series its deterministic runs read, hourly or daily) at a date the recipe decides. The model
holds the record and adjusts it to its own elevations; the recipe holds only the date, in the event column
`temperature_date`.

<!-- snippet: skip needs a study's recipe, catalog and temperature record -->
```python
from stochastics.chains.record import ChainRecord
from stochastics.recipe.temperature import with_record_temperature

calendar = ChainRecord(ticks, 1.0, valid=valid, record_id="temperature")   # the record's calendar and gaps
hot = with_record_temperature(warm, calendar)                    # rainfall frequency: temperature_date = D'
hot = with_record_temperature(sst_recipe, calendar, catalog=catalog)   # storm transposition: the storm's day
```

- **Storm transposition:** the day of the storm date, so the weather is the storm's own. The declaration also starts
  each event at its storm's real date (the storm date less the antecedent offset), so the model reads its calendar
  inputs, such as an annual melt-rate pattern, on the storm's own days. A recipe with co-transposed temperature takes
  that calendar with `with_storm_dates(recipe, catalog=catalog)` after `with_temperature`.
- **Rainfall frequency:** the resampled date D' the initial conditions read, so the starting snowpack and its weather
  come from one day. Declare the temperature after the initial conditions. Without initial conditions, D' is drawn
  here on the same stream (`EventDate.Window`), within 14 days of the event date (`mode="date"`) or in its calendar
  month (`mode="season"`), among the days whose window the record covers.
  Lay out the cells before either date draw. For RRFT cells the stand-alone temperature draw uses
  the same water-year anchoring as the initial conditions, even when a date window crosses 1 October.
  If the assigned year has no eligible window for a routed event, generation fails. With initial
  conditions, weather reuses the selected state date.

Each routed event's window, moved to its temperature date and starting at t0 with n steps of length dt, must lie on
valid record steps over the whole calendar days [day(t0 - dt), ceil_day(t0 + (n - 1) dt)): the day before the window
(the model reads it for its first daily extremes and evapotranspiration) through the day of the last step's start.
The record must also hold a valid sample at or after the last step's start and, in each of those days, one after its
first midnight (a daily record holds the stamp of the midnight after the window), as the model reads it.
Otherwise the declaration is refused and names the event. The recipe records the record's fingerprint, so the model can
check it holds the same record. The rule is stated in
[Section 30.15](../contracts.md#3015-event-dates-and-the-temperature-record-at-the-event-date).

## Per-unit states

A sub-basin run by hydrologic response units writes one state-record column per unit state, named
`ic__{token}.{stem}[{unit-guid}]` (`stochastics.records.states.hru_state_parameter`): the unit's deficit and canopy
storage and its snow pack's water equivalent, cold content, liquid water and, for a temperature-index pack, its two
antecedent temperature indices. They are read at D' like any other column.

::: stochastics.recipe.initial_conditions

::: stochastics.recipe.temperature

::: stochastics.recipe.seasonal_window

::: stochastics.recipe.ic_diagnostics


### Unit and sampling-seed provenance

The state record and recipe must use the same unit system. When model declarations are supplied, each selected
column must match their kind and units; mismatches are refused before sampling. Convert records explicitly first.
The actual initial-condition master seed, derived `EventDate.Window` seed and stream layout are stored in
`configuration.event_dependence.seed`, including an explicit `master_seed` override. The recipe's global forcing
seed stays unchanged: overriding this one stream does not relabel the forcing draws already in the recipe.
