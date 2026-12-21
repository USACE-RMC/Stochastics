# Importance sampling a storm-transposition study, end to end

This guide runs a parametric storm-transposition (SST) study the way an importance-sampled production run does, on a
catalog small enough to run here: it builds the target design, draws Poisson years naively and with a defensive
parent-bin proposal, lays both over enumerated water-year cells, reads the annual exceedance of the basin rainfall with
the cell estimator, checks the weights, and shows where routing and the post-processor take over. It ends with how to
choose a design and read its diagnostics. The formulations are on the technical-reference pages
[Parametric storm transposition](../technical-reference/parametric-sst.md),
[Water-year cells](../technical-reference/water-year-cells.md),
[Site mixture](../technical-reference/site-mixture.md) and
[Sampling diagnostics](../technical-reference/sampling-diagnostics.md).

## The catalog and the target design

The synthetic catalog is the one of the [parametric SST guide](parametric-sst.md): one row of twelve cells, a
two-cell watershed whose cells are its sub-basins, and sixty four-hour storms over thirty years.

```python
from datetime import datetime, timedelta

import numpy as np

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.kernels import ResponseKernels

rng = np.random.default_rng(3)
grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=12, crs="EXAMPLE")
storms = []
for _ in range(60):
    field = rng.gamma(2.0, 1.0, size=(4, 1, 12)) * rng.pareto(4.0) * 0.5
    date = datetime(1990, 1, 1) + timedelta(days=int(rng.integers(0, 30 * 365)))
    storms.append(CatalogStorm(field.astype(np.float32), 0, 0, 1.0, date, 0, 0, float(field.sum(0).max()), 30.0))
catalog = StormCatalog(grid, storms, 30.0, 2.0, 1.0)
basin = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
sub_basins = [CellWeightMask(grid, [0], [1.0], 1.0), CellWeightMask(grid, [1], [1.0], 1.0)]
domain = CellWeightMask(grid, list(range(12)), [1.0] * 12, 12.0)
kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain), sub_basins).prepare()
```

The target model is an annual GEV of the basin's 2-hour depth, run as Poisson years at the catalog's rate, each event's
pattern drawn from the kNN donor set of its magnitude. A magnitude stratification of the parent gives the bins a
proposal can re-weight. The design is prepared once; every recipe generated from it reuses the prepared sampler.

```python
from stochastics.recipe import GridDeclaration
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.designs import ParametricTranspositionDesign

parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, 2.0, "mm")
strata = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=6, scale="normal",
                                 rule="uniform_in_probability")
design = ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=strata, pattern_neighbours=10)
design.prepare(catalog, kernels)
model_grid = GridDeclaration(1.0, 8, 2.0, unit_system="Metric")
bins = design.parent_sampler.bin_count
print(bins, "parent bins")
```

```text
6 parent bins
```

## Naive draws and a defensive parent-bin proposal

The naive run draws each parent bin at its nominal mass. The importance run draws the bins from a proposal: here an
even mixture of the nominal masses and equal shares, which spends more events on the rare bins and, because half of
the proposal is the target law, keeps every likelihood ratio below 2. Each event of the importance run carries its
full likelihood ratio (the bin's mass over its proposal, times the conditional pattern ratio) in `log_weight`.

```python
from stochastics.recipe.sst import generate_sst_poisson_years

ends = np.array([b.upper_bound for b in design.parent_sampler.magnitude.stratification_bins])
ends[-1] = 1.0
nominal = np.diff(np.r_[0.0, ends])
proposal = 0.5 * nominal + 0.5 / bins

naive = generate_sst_poisson_years(design, catalog, kernels, grid=model_grid, years=4000, master_seed=21,
                                   below_threshold="zero-event")
weighted = generate_sst_poisson_years(design, catalog, kernels, grid=model_grid, years=4000, master_seed=22,
                                      below_threshold="zero-event", proposal_probabilities=proposal)
ratios = np.exp(np.asarray(weighted.events()["log_weight"]))
print(f"largest likelihood ratio {ratios.max():.2f}")
```

```text
largest likelihood ratio 1.32
```

## Lay the events over water-year cells

A per-year study enumerates the record water years as cells, so each event's initial conditions come from a known
year rather than a drawn one. `lay_cells(..., replace_years=True)` spreads the events of a Poisson-year recipe over the
cells in row order; with a state record, `add_initial_conditions(laid, catalog, record, per_year=True)` then reads each
cell's own water year. Rainfall does not depend on the water year, so this example reads the cells without initial
conditions.

```python
from stochastics.recipe.cells import cell_inputs, lay_cells

water_years = [2001, 2002, 2003]
laid_naive = lay_cells(naive, water_years=water_years, replace_years=True)
laid_weighted = lay_cells(weighted, water_years=water_years, replace_years=True)
print(laid_weighted.manifest.counts.synthetic_years, "cells")
```

```text
3 cells
```

## Read the annual exceedance

`estimate_cells` reads the annual exceedance $`P(q) = \sum_c m_c\,[1 - e^{-\lambda \hat P_c(q)}]`$ from the events and
the inputs `cell_inputs` takes from the laid recipe. The ordinary normalization reads the exact likelihood ratios and is
unbiased for each cell's event exceedance; the self-normalized default reads them as relative weights. The rate is the
recipe's annualizing arrival rate.

```python
from stochastics.sampling.cells import estimate_cells

rate = float(naive.manifest.annualization["arrival_rate"])
levels = np.array([3.0, 6.0, 10.0])


def curve(laid, normalization):
    depth = np.asarray(laid.events()["basin_average_depth"])
    return estimate_cells(values=depth, levels=levels, rate=rate, **cell_inputs(laid, normalization=normalization))


plain = curve(laid_naive, "self-normalized")
tilted = curve(laid_weighted, "ordinary")
z = (tilted.probability - plain.probability) / np.hypot(tilted.standard_error, plain.standard_error)
print("naive   ", np.round(plain.probability, 5), np.round(plain.standard_error, 5))
print("weighted", np.round(tilted.probability, 5), np.round(tilted.standard_error, 5))
print("standard-error ratio", np.round(tilted.standard_error / plain.standard_error, 2))
assert np.all(np.abs(z) <= 4.0)
```

The two runs estimate the same curve within their standard errors, and at the rare levels the weighted run's
standard error is a fraction of the naive run's (here about 0.7, 0.25 and 0.07 of it at the three levels, for the
same number of years). A study grades a design by that ratio at the AEPs it reports, against the naive run it
replaces.

## Check the weights

`cell_diagnostics` reports, for each cell, each cell and stratum, and the run, the Kish effective size of the weights,
its ratio to the events, the largest weight's share and warning bits: `1`, the effective size is below 5 % of the events
(degenerate weights); `2`, one event carries more than 10 % of the weight; `4`, a row holds no events or no positive
weight.

```python
from stochastics.sampling.cells import cell_diagnostics

inputs = cell_inputs(laid_weighted, normalization="ordinary")
table = cell_diagnostics(inputs["cells"], inputs["weights"], strata=inputs["strata"])
print(table["cell"][:3], np.round(table["ess_ratio"][:3], 3), table["warning"].max())
```

A defensive proposal keeps the ratios near one, so no row is flagged. Each estimate also returns `ess_annual`, the
number of independent synthetic years with the same binomial error, and `relative_plugin_correction`, the concave
link's second-order bias over the estimate (above 5 % the budget is too thin at that level).

## Routing and the post-processor

A routed study passes the laid recipe through its model, then assembles each target with the water-year cell measure
and computes the sampling diagnostics. These steps need a model holder and its routed responses.
Attach per-year initial conditions and fragility draws after the layout. If a routing view is needed, keep
the source fingerprint and event indices when constructing the response table.

<!-- snippet: skip needs a model holder, a state record and routed responses -->
```python
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.diagnostics import sampling_diagnostics
from stochastics.postprocess.measures import WaterYearCells
from stochastics.postprocess.table import EventTable
from stochastics.recipe.initial_conditions import add_initial_conditions
from stochastics.recipe.importance import routing_recipe

warm = add_initial_conditions(laid_weighted, catalog, record, per_year=True)
routed = routing_recipe(warm)            # the view a model replays
# ... replay `routed` through the model and read its responses ...
table = EventTable.from_recipe(warm, responses)
measure = WaterYearCells(pseudo_years=table.cell_pseudo_years, normalization="ordinary")
curves = assemble(table, measure, levels=level_grids, aeps=aeps)
diagnostics = sampling_diagnostics(table, measure)
```

The pseudo-year count must match the layout. The IID example uses exact event likelihood ratios.
For fixed quotas with `importance_weighted` magnitude sampling, use `normalization="self-normalized"`.
Use `count_law="annual"` for annual strata or rainfall-frequency cells. The
[water-year cell reference](../technical-reference/water-year-cells.md) gives the estimator and its limits.

## Choosing a design

| Study | Design | Generator | Estimator |
|---|---|---|---|
| Nonparametric SST, rare basin rainfall | `EnumeratedDepthDesign` severity strata | `generate_sst_fixed_quota` | stratified, self-normalized |
| Nonparametric SST, every sub-basin as precise | `SiteMixtureDesign` (one severity axis per sub-basin, a defensive share) | `generate_sst_fixed_quota` | water-year cells, ordinary |
| Parametric SST, one event a year | `ParametricTranspositionDesign` with a magnitude stratification | `generate_sst_fixed_quota(weight_scope="fixed-quota-annual")` | water-year cells, annual law |
| Parametric SST, every storm of a year | the same design | `generate_sst_poisson_years`, with `proposal_probabilities` for the rare bins | water-year cells, Poisson law, ordinary |
| Parametric SST, small or edge sub-basins | the same design with `pattern_tilt` (a `SiteMixture` over the pairs) | either generator | water-year cells, ordinary |

Keep a defensive share of the target law in every proposal: it bounds every likelihood ratio by its reciprocal, so the
frequent end of the curve never rests on a few heavy events. Prefer the simplest design that meets the precision the
study needs at its reported AEPs, and read the diagnostics of every run: a degenerate or dominated cell, or a plug-in
correction above 5 %, means the run needs more events or a broader proposal there.
