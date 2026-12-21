# Annual curves from water-year cells

A per-year storm-transposition run draws a record water year for each synthetic year, and the year's storms read
their initial conditions in it. When the rare end of a curve is driven by the water year (a reservoir that is
already full), sampling the water years adds noise, and importance-sampling the storms by multiplying their
weights over a year collapses the effective number of years. The water-year cell estimator enumerates the water
years instead and samples only the storms inside each. This guide shows the estimator on a small world with a
known answer, then the recipe steps that lay a run over cells. The equations are on the
[technical-reference page](../technical-reference/water-year-cells.md).

## The estimator on a known world

Three equally likely water years; given the year, storms arrive at 3 a year and their responses are exponential
with a scale that depends on the year. The exact annual exceedance is the mean over the years of
$`1 - e^{-3 e^{-q/\theta}}`$.

```python
import numpy as np

from stochastics.sampling.cells import estimate_cells

rng = np.random.default_rng(1)
thetas = np.array([1.0, 2.0, 4.0])
cells = np.repeat(np.arange(3), 20_000)          # 20,000 storms in each water year
values = rng.exponential(thetas[cells])
levels = np.array([3.0, 6.0, 10.0])

estimate = estimate_cells(cells, values, levels, rate=3.0)
exact = np.mean(1.0 - np.exp(-3.0 * np.exp(-levels[None, :] / thetas[:, None])), axis=0)
print(np.round(estimate.probability, 4), np.round(exact, 4))
print(np.round(estimate.standard_error, 5))
assert np.all(np.abs(estimate.probability - exact) <= 4 * estimate.standard_error)
```

Each estimate comes with its delta-method standard error, the second-order plug-in correction
(`plugin_correction`; its ratio to the estimate should stay below 5 %), and two effective sizes: `ess_annual`, the
number of independent synthetic years with the same binomial error, and `ess_event`, the Kish size of the
exceeding storms.

```python
print(np.round(estimate.relative_plugin_correction, 5))
print(np.round(estimate.ess_annual))
```

## Importance-sampled storms inside the cells

Storms drawn from a wider law carry their likelihood ratios as weights; each cell's share is self-normalized, so
only ratios within a cell matter.

```python
proposal = 3.0 * thetas[cells]
values = rng.exponential(proposal)
weights = (proposal / thetas[cells]) * np.exp(-values / thetas[cells] + values / proposal)

weighted = estimate_cells(cells, values, levels, weights=weights, rate=3.0)
print(np.round(weighted.probability, 4))
```

`cell_diagnostics` flags a cell whose weights degenerate (Kish size below 5 % of its storms) or are dominated by
one storm:

```python
from stochastics.sampling.cells import cell_diagnostics

table = cell_diagnostics(cells, weights)
print(table["cell"], np.round(table["ess_ratio"], 3), table["warning"])
```

## A breach capacity drawn once a year

A dam's breach capacity belongs to the year, not the storm. Pseudo-years share one capacity draw among their
storms, and the pseudo-years of a water year form one Monte Carlo group, so their spread carries the capacity's
own noise. The failure flag is the response, and the level 0.5 reads its exceedance.

```python
pseudo_years, per_year = 500, 30
capacity = rng.normal(8.0, 1.5, pseudo_years)
year = np.repeat(np.arange(pseudo_years), per_year)
loads = rng.exponential(2.0, year.size)
failed = (loads >= capacity[year]).astype(float)

apf = estimate_cells(year, failed, np.array([0.5]), rate=3.0, groups=np.zeros(pseudo_years, dtype=np.int64))
print(round(float(apf.probability[0]), 4), round(float(apf.standard_error[0]), 4))
```

## Laying a recipe over the cells

A single-pass recipe of independent rows is spread over the record water years, then its initial conditions and
fragility uniforms are added; `cell_inputs` returns the estimator's arguments. These steps need a storm catalog
and a state record.

<!-- snippet: skip needs a storm catalog, its kernels and a state record -->
```python
from stochastics.recipe.cells import cell_inputs, lay_cells
from stochastics.recipe.fragility import add_fragility
from stochastics.recipe.initial_conditions import add_initial_conditions, record_water_years
from stochastics.sampling.cells import estimate_cells

laid = lay_cells(recipe, water_years=record_water_years(record), pseudo_years=4)
warm = add_initial_conditions(laid, catalog, record, per_year=True)  # each cell's own water year
fragile = add_fragility(warm, structures)
# ... route the recipe, then read each target's responses:
curve = estimate_cells(values=responses, levels=levels, rate=arrival_rate, **cell_inputs(fragile))
```

The layout splits each stratum by largest remainder of the allocation (equal by default) and deals indices
round-robin over pseudo-years. Ordered probability slices use a separate seeded shuffle before the split.
Every water year keeps equal target mass even with unequal sampling effort. Attach initial conditions and
capacities after the layout. Use `per_year=True` to read the assigned water years and match the layout's
pseudo-year count in `WaterYearCells`.

For breach probability, compare each routed load with its shared capacity and pass the event indicators as
`values` with `levels=[0.5]`. Use the annual law for rainfall-frequency and annual SST strata. For SST events
use the Poisson law with the event rate. A pseudo-year contains integration samples, so treating any hit
among those samples as an annual failure makes the estimate depend on the simulation budget.

`annual_failure_flags` rejects these integration samples. The cell interfaces require
`PointEstimate`. For a predictive pass with different rates, keep the knowledge groups together
and use predictive assembly on the original recipe. Annualize each group at its own rate before
taking the weighted mean. With unit event exceedance the correct value is the weighted mean of
`1 - exp(-rate)` over groups. Applying this nonlinear function once to the mean rate overstates it
when the rates differ.
