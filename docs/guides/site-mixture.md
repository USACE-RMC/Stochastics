# Even precision at every site: site-mixture importance sampling

A storm-transposition study reads its rare floods at many sites. Sampling the storms by basin severity estimates the
sub-basins under the main storm tracks well and the small or edge sub-basins poorly, because few sampled storms put
their rain in those sub-basins' tails. A site mixture spends the events on every site's tail instead. This guide
shows the proposal on a small finite law with a known answer, then the steps that use it in a nonparametric and a
parametric study. The equations are on the [technical-reference page](../technical-reference/site-mixture.md).

## The proposal on a known law

A finite law of 20,000 items (think: storm-placement pairs) with three sites. Site `a` responds to most items; site
`c` is reached by few. A mixture with one axis per site draws each site's tail about equally often.

```python
import numpy as np

from stochastics.sampling.site_mixture import SiteMixture

rng = np.random.default_rng(4)
n = 20_000
nominal = rng.dirichlet(np.ones(n))
common = rng.gamma(2.0, size=n)
sites = {"a": common * rng.gamma(4.0, size=n),
         "b": common * rng.gamma(1.0, size=n),
         "c": common * rng.gamma(0.2, size=n)}

mixture = SiteMixture.build(nominal, sites, defensive=0.1)
print(round(mixture.max_weight, 2))                # at most 1 / defensive
assert mixture.max_weight <= 10.0 + 1e-9
```

Each site's tail at a nominal survival of one in a thousand, and the variance of the self-normalized estimate from
`events` draws, `(1/n) sum_j p_j (1(x_j > q) - P)^2 / h_j`, against plain sampling (`h = 1`):

```python
events = 10_000
for name, values in sites.items():
    order = np.argsort(values)[::-1]
    level = values[order][np.searchsorted(np.cumsum(nominal[order]), 1e-3)]
    tail = values > level
    p = nominal[tail].sum()
    plain = np.sqrt(np.sum(nominal * (tail - p) ** 2) / events)
    mixed = np.sqrt(np.sum(nominal * (tail - p) ** 2 / mixture.ratio) / events)
    print(name, round(mixed / plain, 3))           # below 1 at every site
    assert mixed < plain
```

Real draws confirm it: the reweighted share of draws above each site's level estimates the nominal tail.

```python
items = mixture.sample(rng.random(200_000))
weights = np.exp(mixture.log_likelihood_ratio(items))
values = sites["c"]
order = np.argsort(values)[::-1]
level = values[order][np.searchsorted(np.cumsum(nominal[order]), 1e-3)]
estimate = np.sum(weights * (values[items] > level)) / np.sum(weights)
print(round(estimate, 5), round(nominal[values > level].sum(), 5))
```

## Nonparametric SST

The items are the catalog's pairs. Build the mixture over the basin's pair table and one axis per sub-basin (the
sub-basins' critical-duration depths at the same pairs), draw the pairs with `SiteMixtureDesign`, lay the events over
the record water years, and route the routing view: the same events under the uniform design's weights, which the
model run checks.

<!-- snippet: skip needs a study's catalog, kernels, sub-basin depth tables and model holder -->
```python
from stochastics.recipe.cells import cell_years, lay_cells
from stochastics.recipe.importance import routing_recipe
from stochastics.recipe.initial_conditions import add_initial_conditions, record_water_years
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.transposition.importance import SiteMixtureDesign

axes = {"basin": table.depths, **{name: depths for name, depths in sub_basin_depths.items()}}
mixture = SiteMixture.build(table.nominal_probabilities, axes, defensive=0.1)
recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, table), catalog, kernels, grid=grid,
                                  events_per_stratum=20_000, master_seed=seed)
laid = lay_cells(recipe, water_years=record_water_years(record))
laid = add_initial_conditions(laid, catalog, record, mode="season", declarations=declarations,
                              cell_years=cell_years(laid))
routed = routing_recipe(laid)       # replay `routed`; read the responses with `laid`'s weights
```

The responses are read with the water-year cell measure (`stochastics.postprocess.measures.WaterYearCells`) over
the site-mixture recipe's weights, joined to the routed events by `event_index`. The weights are exact likelihood
ratios, so read them with `normalization="ordinary"`, which is unbiased; the self-normalized default reads tilted
designs slightly high.

## Parametric SST

A parametric event's magnitude comes from its parent and its pattern from the magnitude's kNN donor set. The site
tilt draws the pattern within the donor set toward the pairs that put a large share of their basin depth on each
sub-basin; the magnitudes are unchanged and every row carries its conditional ratio.

<!-- snippet: skip needs a study's catalog, kernels and parent -->
```python
from stochastics.transposition.designs import ParametricTranspositionDesign

shares = {name: depths / table.depths for name, depths in sub_basin_depths.items()}
tilt = SiteMixture.build(table.nominal_probabilities, shares, defensive=0.2)
design = ParametricTranspositionDesign(parent, "in", (0.5, 1.0), magnitude=magnitude, pattern_tilt=tilt)
```

The tilt needs parent strata (`magnitude`) and kNN pairing, and replaces the depth exponent. The design records it by
its fingerprint; `ParametricTranspositionDesign.from_dict` takes it again as `pattern_tilt`.

The parent strata importance-sample the magnitude. In annual strata every stratum gets the same quota of years. For
Poisson years, stratify the event law and draw the strata from an IID proposal; each event then carries its full
likelihood ratio. Both recipes are re-laid over the record water years and routed one event a year:

<!-- snippet: skip needs a study's catalog, kernels, parent, state record and model holder -->
```python
from stochastics.recipe.sst import generate_sst_poisson_years
from stochastics.sampling.stratify import MagnitudeStratification

events_law = MagnitudeStratification(min_aep=1e-6, max_aep=0.5, number_of_bins=40, scale="normal",
                                     rule="uniform_in_probability")
design = ParametricTranspositionDesign(parent, "in", (0.5, 1.0), magnitude=events_law, pattern_tilt=tilt)
design.bind_depth_table(table)
recipe = generate_sst_poisson_years(design, catalog, kernels, grid=grid, years=1_000, master_seed=seed,
                                    below_threshold="zero-event", proposal_probabilities=[1 / 40] * 40)
laid = lay_cells(recipe, water_years=record_water_years(record), replace_years=True)
laid = add_initial_conditions(laid, catalog, record, mode="season", declarations=declarations, per_year=True,
                              cell_years=cell_years(laid))
routed = routing_recipe(laid)       # one event a year; the weights stay in `laid` and in `routed`
```

Read the responses with the cell estimator under the ordinary normalization (`cell_inputs(laid,
normalization="ordinary")`, `count_law="poisson"` at the parent's rate, or `"annual"` for annual strata).
