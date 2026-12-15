# Recipes in cloud compute

A cloud-compute run routes thousands of events in parallel jobs. Stochastics plans it the way it plans a run on one
machine: **decide once, fan out**. One planner job generates the whole recipe at one master seed, exactly as a whole
run does; the event jobs only read their rows and route them; one fan-in job joins every job's responses with the
planner's recipe. No job draws, and no job computes a position, a realization or a weight of its own, so a planned
run is the whole run, bit for bit: the same decisions, the same forcing and the same frequency curves.

```
planner (1)   generate the recipe at the master seed  ->  recipe/  +  slices/ (index.json, slice-00000.parquet, ...)
event jobs    read index.json, one slice and the recipe's side tables; take the job's rows; materialize; route
fan-in (1)    read recipe/ and every job's responses  ->  EventTable.from_recipe  ->  assemble
```

Every family and mode the generators write plans this way: Mode 1 and Mode 2 in all three modes with their
knowledge sources and secondaries, every storm-transposition design and event sampler, and the chain designs. The
normative text is [contracts Section 30.10](../contracts.md).

## Plan the run

The planner writes the recipe directory, then cuts its rows into slices. A job is one row by default (one chain
for the chain designs); `rows_per_job` groups several rows into one job. A slice holds 1,000 rows by default, rounded
up to whole jobs, so a job lies in one slice.

```python
from pathlib import Path

import numpy as np

from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import Uniform
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import generate_rainfall_frequency, magnitude_events_per_realization
from stochastics.recipe.slices import read_job, read_slice_index, write_slices
from stochastics.sampling.stratify import MagnitudeStratification

grid = GridDeclaration(1.0, 4, 2.0)
units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                          "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
patterns = PreparedStormPatterns(grid, units, [[[1.0, 1.0, 0.0, 0.0]]], pattern_keys=["pulse"], weights=[1.0],
                                 eligible_months=[[True] * 12])
magnitude = MagnitudeStratification(0.1, 0.9, 4, "uniform", "midpoint")
curve = FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0)

recipe = generate_rainfall_frequency(curve=curve, magnitude=magnitude, grid=grid, patterns=patterns.summary,
                                     units=units, events_per_bin=5, master_seed=12345,
                                     seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
plan = Path("plan")
write_recipe(plan / "recipe", recipe)
index = write_slices(recipe, plan / "slices", events_per_slice=8, first_job_number=1)
print(magnitude_events_per_realization(magnitude, 5), index.jobs, len(index.slices))
```

```text
20 20 3
```

`magnitude_events_per_realization` (Mode 2), `fixed_quota_events_per_realization` (fixed-quota storm
transposition) and `chain_events_per_realization` (chains) give a realization's job count before the plan runs, so
a compute manifest can size its event jobs in advance; the slice index records the count of every run.

## Run one event job

An event job knows its event number. The index turns it into the job and its rows; the job reads the recipe's side
tables without its event chunks and its one slice, and gets a rows view: the whole run's rows under the whole run's
manifest, so its fingerprint is the recipe's and every apply kernel reads it as it reads the whole recipe.

```python
from stochastics.apply import write_rainfall_event

index = read_slice_index(plan / "slices")
tables = read_recipe(plan / "recipe", events=False)
job = index.job_of(7)
rows = read_job(plan / "slices", job, recipe=tables, index=index)
event = int(rows.events()["event_index"][0])
forcing = np.empty((1, grid.window_steps))
write_rainfall_event(rows, event, patterns, forcing)

whole = np.empty((1, grid.window_steps))
write_rainfall_event(recipe, event, patterns, whole)
print(job, event, rows.fingerprint == recipe.fingerprint, np.array_equal(forcing, whole))
```

```text
6 6 True True
```

A slice is checked against its byte and content SHA-256 in the index, its metadata and its event range; a missing,
altered or misnumbered slice, or a slice of another recipe, is refused. A row the recipe does not route is a job
too: it routes nothing.

## Fan in

The fan-in joins every job's responses with the planner's recipe, in any order. A job that failed or returned
nothing leaves its rows' responses missing; they keep their planned weights and are read under the measure's
missing-event policy. A rows view is refused here: the weights are the whole run's.

```python
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import StratifiedAnnual
from stochastics.postprocess.table import EventTable
from stochastics.responses import ResponseMetadata, RoutedResponses

metadata = ResponseMetadata(recipe.fingerprint, "toy", "", {"peak": {"units": "in", "harvest": "peak"}}, "guide",
                            "0")
parts = []
for job in range(index.jobs):
    events = read_job(plan / "slices", job, recipe=tables, index=index).events()
    parts.append(dict(event_index=events["event_index"], realization_id=events["realization_id"],
                      value__peak=events["target"], status=np.zeros(events.rows, np.int8)))
columns = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
table = EventTable.from_recipe(read_recipe(plan / "recipe"), RoutedResponses.from_wide(metadata, columns))
curves = assemble(table, StratifiedAnnual(), levels=np.linspace(10.0, 20.0, 6), aeps=[0.5, 0.1])
print(table.weight.sum().round(12))
```

```text
1.0
```

## Large plans

A single-pass plan of more than 20,000,000 rows held as one chunk is refused (`check_plan_size`, code
`plan-size`): cut it into whole-strata chunks first (`Recipe.rechunk(strata_per_chunk=...)`). A `FullUncertainty`
plan is always cut into whole realizations. Generating and writing a plan costs seconds to minutes against the
minutes each routing job takes.

## The retired per-event layout

Earlier development builds let each cloud-compute event derive its own seeds (`cc-per-event`). Such a run drew a
different realization of the same law than the whole run, so it could not equal the whole run. That layout is retired: every reader refuses a recipe naming it, non-null `cc_seeds` or a
`configuration.cc_event` record (code `retired-layout`).

## Limits

The equality of a planned run and the whole run is arithmetic: it is proven bit for bit by the tests, not a
scientific validation of any design, which stays unqualified.
