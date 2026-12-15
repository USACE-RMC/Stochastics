# Parametric storm transposition

Parametric storm transposition keeps the catalog's storms as patterns and takes each synthetic event's basin-average
depth from a parent distribution. This guide fits the parent to the catalog's pooled (storm, placement) pairs, builds a
parametric design, generates its recipe in either annual layout, and checks the rainfall it implies on the basin and on
every sub-basin before any routing. The formulation is on
[Parametric storm transposition](../technical-reference/parametric-sst.md).

## A small catalog

The examples use a synthetic catalog: one row of twelve cells, a two-cell watershed whose cells are its two sub-basins,
and sixty four-hour storms over thirty years. A study binds its own catalog and kernels the same way.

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

## Fit the parent to the pooled pairs

`fit_basin_parent` fits a GPD to every pair above the threshold, each weighted by its nominal probability, at the
counted rate $`\lambda = R\,S(u)`$. `season="seasonal"` fits the two-season point process instead; its definition is the
`CompetingRisks` maximum of the seasons' annual GEVs. The parent's reference rate is $`\lambda`$, so the recipe binds the
catalog re-rated to it.

```python
from stochastics.transposition.basin_parent import fit_basin_parent

fit = fit_basin_parent(kernels, threshold=1.0, depth_units="mm", critical_duration_hours=2.0)
rated = fit.rated_catalog(catalog)
rated_kernels = ResponseKernels(rated, basin, kernels.placement_region, sub_basins).prepare()
print(f"{fit.rate:.3f} exceedances a year of {fit.operative_storm_rate:.1f} storms")
```

## Generate the recipe

The design pairs each parent magnitude with a pattern whose depth is near it: by default (`pattern_pairing="knn"`)
the pattern comes from the storms nearest the magnitude on the critical-duration severity axis, at least
`pattern_neighbours` of them (50 by default; this small catalog uses 10). Poisson synthetic years suit a
peaks-over-threshold parent; under the default `empirical` rule each year also holds the catalog's pairs below the
threshold at their catalog rates, so the storm rate `R` is passed.

```python
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_poisson_years
from stochastics.transposition.designs import ParametricTranspositionDesign

model_grid = GridDeclaration(1.0, 8, 2.0, unit_system="Metric")
design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0),
                                       minimum_pattern_depth=fit.minimum_pattern_depth, pattern_neighbours=10)
recipe = generate_sst_poisson_years(design, rated, rated_kernels, grid=model_grid, years=500, master_seed=7,
                                    storm_rate=fit.operative_storm_rate)
print(recipe.manifest.weight_scope, recipe.manifest.counts.synthetic_years)
```

Annual strata draw one year per row in bins of the annual non-exceedance; the design then needs a magnitude
stratification.

```python
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.sampling.stratify import MagnitudeStratification

bins = MagnitudeStratification(min_aep=1e-4, max_aep=0.99, number_of_bins=10, scale="uniform",
                               rule="uniform_in_probability")
annual_design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0), magnitude=bins,
                                              minimum_pattern_depth=fit.minimum_pattern_depth, pattern_neighbours=10)
annual = generate_sst_fixed_quota(annual_design, rated, rated_kernels, grid=model_grid, events_per_stratum=20,
                                  master_seed=7, weight_scope="fixed-quota-annual",
                                  storm_rate=fit.operative_storm_rate)
print(annual.manifest.weight_scope, annual.manifest.counts.synthetic_years)
```

An annual-maximum parent (an annual GEV or kappa, an Atlas 14 GEV times an areal reduction factor, a regional growth
curve) runs in either layout too. In Poisson years its annual law $`G`$ becomes the event law at the catalog's own rate
$`\lambda`$, with event survival $`-\ln G(x)/\lambda`$, so the largest event of each year still follows $`G`$ and every event
of the year is routed; such a parent binds the catalog as it is, not re-rated.

```python
from pynumerics.distributions import KappaFour
from stochastics.sampling.parent import RainfallParentDefinition

kappa = RainfallParentDefinition.annual_distribution(KappaFour(2.0, 0.6, -0.1, 0.2), 2.0, "mm")
kappa_years = generate_sst_poisson_years(ParametricTranspositionDesign(kappa, "mm", (0.5, 1.0), pattern_neighbours=10),
                                         catalog, kernels, grid=model_grid, years=500, master_seed=7)
print(kappa_years.manifest.counts.synthetic_years, kappa_years.manifest.configuration["below_threshold_events"]["rate"])
```

Choose the layout by what is routed. Annual strata route one storm a year, the year's largest: the rainfall curve is the
strata's quadrature of the parent (unbiased inside the interior bins under `uniform_in_probability`) and rare years are
cheap, but a flow curve read from them holds only at the rare end, where the year's largest
storm makes the year's largest flood. Poisson years route every storm of every year: use them for flow frequency at the
frequent end, where a year's second storm or a wet antecedent state can make the larger flood, and for responses that
accumulate over a year's storms.

Both recipes carry the replay columns of the event-scope parametric recipe (`storm_index`, `placement_index`, `month`,
`multiplier`, `raw_weight`, `basin_average_depth`, `target`, `pair_index`, and `nonexceedance` under parent strata) and
`year_id`. Both are `PointEstimate` recipes: annual strata in `FullUncertainty` are refused (code `sst-mode`), because
the routing model replays the annual layouts in point-estimate mode only.

### Pattern pairing

`pattern_pairing="knn"` draws each event's pattern from its magnitude's donor set: the (storm, placement) pairs nearest
the magnitude on the log critical-duration depth axis, every tie included, until they hold `pattern_neighbours`
distinct storms. A rare magnitude therefore meets the catalog's deepest storms, and its scale factor stays as small as
the catalog allows. `pattern_pairing="rank-band"` keeps the alignment bands of the reference sampler, the rule of every
recipe recorded without the option. The recipe records the choice in its design configuration and each row's donor-set
size in `diag__donor_pair_count` and `diag__donor_storm_count`; the replay columns are the same under both rules.

```python
banded = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0),
                                       minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")
for rule, chosen in (("knn", design), ("rank-band", banded)):
    run = generate_sst_poisson_years(chosen, rated, rated_kernels, grid=model_grid, years=500, master_seed=7,
                                     storm_rate=fit.operative_storm_rate)
    events = run.events()
    print(rule, run.manifest.configuration["design"].get("pattern_pairing", "rank-band"),
          float(np.max(events["multiplier"])))
```

## Bind a routing model

To route a recipe, pass the routing model's own settings, as the event scope takes them: its `minimum_basin_depth` (an
event below it is a sampled non-exceeding draw, status 2, kept in the weights and not routed), its declared random
`slots` (starting-pool uniforms `u__` and uncertain-reservoir seeds `seed__`, drawn exactly as the event scope draws
them) and its `model_configuration_hash`. A model's adapter
returns all three.

```python
from stochastics.recipe import RandomSlotTable

slots = RandomSlotTable({"slot": ["StartingPool:lake#0"], "kind": ["uniform"], "cadence": ["event"],
                         "group": [None], "row_count": [-1], "row_weights": [[]]})
routed = generate_sst_poisson_years(design, rated, rated_kernels, grid=model_grid, years=500, master_seed=7,
                                    storm_rate=fit.operative_storm_rate, minimum_basin_depth=0.5, slots=slots)
events = routed.events()
print(int((events["status"] == 2).sum()), [name for name in events.names if name.startswith("u__")])
```

Initial conditions then come from the model's state record through
`stochastics.recipe.initial_conditions.add_initial_conditions(recipe, catalog, record, per_year=True)`: one record
water year is drawn per synthetic year, so every event of a year starts from that year's state, and the same record
serves every parent. An empty year of annual strata names no storm and reads no state.

## Check the rainfall before routing

`parametric_rainfall_curves` generates the recipe and reads every row on the basin and each sub-basin at the critical
duration, with Monte Carlo standard errors; the basin curve should reproduce the parent.

```python
from stochastics.recipe.parametric import parametric_rainfall_curves

gev = fit.annual_distribution()
aeps = [0.2, 0.05, 0.01]
check = parametric_rainfall_curves(design, rated, rated_kernels, grid=model_grid, scope="poisson", master_seed=7,
                                   years=2000, storm_rate=fit.operative_storm_rate,
                                   levels=[float(gev.inverse_cdf(1.0 - a)) for a in aeps], aeps=aeps,
                                   sub_basin_names=["west", "east"])
for name, aep, se in zip(check.scales, check.aep_at_level, check.standard_error):
    print(name, np.round(aep, 4), np.round(se, 4))
print(f"share of the event rate above the deepest pair: {check.rate_share_above_deepest_pair:.4f}")
print(check.scale_factors([1.0, 0.1, 0.01, 0.0]))
```

## Study options

A study file selects the same path through its recipe block:

```python
from stochastics.recipe.options import SstOptions

options = SstOptions.from_dict({
    "critical_duration_hours": 72,
    "parent": {"kind": "catalog-pooled-gpd", "threshold": "score-test",
               "threshold_candidates": [1.0, 1.5, 2.0, 2.5]},
    "sampling": {"design": "parametric", "scope": "poisson", "count": 20000},
})
print(options.sampling.scope, options.parent.below_threshold)
```

`stochastics.recipe.study.resolve_parent` resolves `catalog-pooled-gpd` through `fit_basin_parent` on the study's
kernels. The weighted fits behind it are a temporary stopgap until RMC.Numerics 2.4 provides weighted GPD and
point-process fits.
