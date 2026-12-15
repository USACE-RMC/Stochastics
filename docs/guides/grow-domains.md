# Growing a transposition domain (GROW)

`stochastics.domain.grow` grows a storm-transposition domain outward from a basin, instead of taking a hand-drawn
polygon. It follows Hosking and Wallis's regional frequency analysis, grown round one target as a region of
influence, inside the limits storm-transposition practice sets:

- **hard barriers** (mountain divides, stated as published units) are walls: no placement across one is ever in the
  domain, and a storm is not rescaled by more than the **ratio cap**;
- a **similarity surface** of storm characteristics (season, storm width, the wettest day's share of the depth, the
  level) says which placements are candidates and in what order they join, nearest and most alike first;
- the **heterogeneity measure** $`H_1`$ decides: the domain is the largest region of that order with $`H_1 \lt 1`$, and the
  largest with $`H_1 \lt 2`$ is its envelope.

The rule runs on the record and on subsamples of its water years, so every placement carries a membership share, and
the regional parent (GEV growth factors at the 10, 2 and 1 % AEP) is read on the domain with its bounds. The
mathematics is on the technical reference page [GROW transposition domains](../technical-reference/grow-domains.md);
the API is on [stochastics.domain.grow](../reference/grow.md). The SLAM port (`stochastics.domain`, see
[SLAM transposition domains](slam-domains.md)) is a separate method.

**GROW is experimental in this release.** Its verification fails one line on one of two synthetic fields (a
homogeneous region is kept whole less often than the line requires; section 5 of the technical reference), so a
study must opt in with `domain.experimental: true`, and the domain and the regional parent read on it are labelled
`unqualified`. Calling `stochastics.domain.grow` directly, as below, needs no opt-in, and neither does the step
`stochastics.study.sst_steps.grow_domain.run`, whose record carries the same labels as the study's.

The example below is synthetic and runs offline in under a minute (it needs the `geo` extra for shapely). A study
replaces each piece with its own: the AORC grid, the basin's cell-weight mask, a barrier read with
`barrier.read_units` from the Watershed Boundary Dataset, and the daily basin-average depths of every placement.

## 1. The placements and the barrier

A placement moves the basin's mask by a whole number of cells. The barrier is opened where the basin crosses it
(`buffer_barrier`), turned into the package's polygon (`barrier.permitted_polygon`), and every placement gets its
*spill share*: the share of its footprint weight across the barrier.

```python
import numpy as np
import shapely

from stochastics.geometry import CellWeightMask, Grid
from stochastics.domain.grow import barrier, layout
from stochastics.domain.grow.build import buffer_barrier

KM = 1000.0
grid = Grid(0.0, 0.0, KM, KM, 30, 40, "EPSG:5070")          # 30 rows by 40 columns of 1 km cells
cells = [grid.flat_index(12 + r, 8 + c) for r in range(6) for c in range(6)]
mask = CellWeightMask(grid, cells, np.ones(36), 36 * grid.cell_area)  # a 6 by 6 km basin
watershed = shapely.box(8 * KM, 12 * KM, 14 * KM, 18 * KM)

units = shapely.box(0.0, 0.0, 26 * KM, 30 * KM)              # the barrier: everything west of x = 26 km
opened, buffer_m = buffer_barrier(units, watershed, KM)       # opened only where the basin crosses it
permitted = barrier.permitted_polygon(opened)
placements = layout.layout(mask, layout.outside_coverage(permitted, grid))
within = layout.presumed_alike(placements)                   # spill share at most 10 %, connected to the basin
print(placements.count, "placements,", int(within.sum()), "within the wall")
```

## 2. The exceedance tables

The statistics read a lattice of sites (here every 2 km). Each site keeps its largest declustered 72-hour depths
(`rate` a year), their water months, the wettest day's share of each and the storm-width readings at two lags, all from a cube of daily
basin-average depths with one column per placement. The cube here is synthetic: a shared wet-day series with a
smooth spatial gradient and some site noise.

```python
from stochastics.domain.grow.exceedances import exceedance_tables

rng = np.random.default_rng(42)
first_day = np.datetime64("1989-10-01")
days = int((np.datetime64("2009-10-01") - first_day).astype(int)) + 2
wet = rng.gamma(0.3, 6.0, size=(days, 1)) * (rng.uniform(size=(days, 1)) < 0.35)
field = rng.standard_normal((days, 2))
tilt = field[:, :1] * placements.row_shift / 30.0 + field[:, 1:] * placements.column_shift / 40.0
cube = (wet * np.exp(0.3 * tilt + 0.15 * rng.standard_normal((days, placements.count)))).astype(np.float32)

sites_at = layout.lattice(placements, layout.lattice_step(2.0, placements.cell_km))
sites = exceedance_tables(cube, placements.row_shift, placements.column_shift, sites_at, [2, 4],
                          placements.cell_km, first_day=first_day, years=np.arange(1990, 2010), rate=5.0)
sites.placement = sites_at                                   # each site's index among the placements
print(sites.size, "sites,", sites.year_count, "water years")
```

## 3. Build the domain

`build` prepares the layout (the walls, the reference disc of one basin area round the basin, the similarity surface
and the order of joining) and evaluates the rule on the record and on subsamples of its years. The settings below
are small so the example is quick; a study keeps the defaults (regions tested on up to 100 sites against 500
simulated regions, 100 subsamples, an 8 km lattice) and fixes `master_seed`.

```python
from stochastics.domain.grow.build import Settings, build

settings = Settings(lattice_km=2.0, homogeneity_sites=40, homogeneity_simulations=100, sampling_resamples=6,
                    master_seed=7)
result = build(placements, sites, 36.0, settings)             # 36 km2: the basin's area

print(int(result.keep.sum()), "placements in the domain,", int(result.envelope.sum()), "in the envelope")
for rung in result.rule.ladder:
    print(f"{rung['sites']:>4} sites, tested on {rung['tested']}: H1 {rung['h1']:+.2f}")
for edge in result.edges:
    print(f"{edge['sector']:>2} {edge['set_by']:<20} {edge['edge_km']:6.1f} km  {edge['frontier']}")
```

`result.rule.ladder` lists the regions tested, from the largest down to the first accepted and then the bisections
between that one and the region refused before it. Each direction says what set its edge, with the count of lattice
sites along the edge behind each reason:

| `set_by` | Meaning |
|---|---|
| `wall` | a hard barrier: the next sites spill more than the share across it |
| `ratio cap` | the next sites' normalization ratio is beyond the cap |
| `tolerance: <name>` | the next sites differ from the basin by more than one tolerance in `season`, `width`, `day_share`, `level` or `elevation` |
| `H1` | the next sites are candidates the heterogeneity test left out |
| `H1 at the soft barrier` | the same, where those sites lie across a soft barrier |
| `unreachable` | candidates no path of candidates reaches |
| `data edge` | the search grid ends |
| `no sites` | the direction holds no site |

The domain always holds the basin and its reference disc, in the record and in every subsample. When no region is
accepted the domain is the reference disc and `result.rule.accepted` is false.

$`H_1`$ chose the domain, so the domain's own $`H_1`$ is below the acceptance by construction. `result.rule.selection`
reads it a second time, against simulated homogeneous worlds run through the same search:

```python
read = result.rule.selection
print(f"H1 {result.homogeneity['h1']:+.2f}, read against the search {read['h1_selected']:+.2f}")
print(f"a homogeneous family is kept whole in {read['whole_kept']:.0%} of worlds and cut this far in {read['cut_p']:.0%}")
```

`h1_selected` is on Hosking and Wallis's scale (below 1 acceptably homogeneous, from 2 definitely heterogeneous) and
is the value to quote; a build with no accepted region has none. `whole_kept` is how often the search keeps a homogeneous family whole. `cut_p` is how often a
homogeneous family is cut at least as far as this domain was: small where the sites left out were left out for
cause, 1 where nothing was cut.

Three inputs are optional. `ratio` is the normalization ratio of each site: the basin's normal over the site's, on
the normal grid the catalog will be normalized by. Without it no level and no ratio cap is read.
`soft_spill` is each placement's footprint share across a soft barrier, which makes the way across it longer without
closing it. `elevation_m` is each site's mean footprint elevation, which adds an elevation tolerance.

`Settings(normalized=False)` reads the level on raw depths (the mean annual maximum within 10 % of the basin's) for a
catalog that is not normalized. `Settings(ratio_cap=None)` removes the cap. `walls=False` and `similarity=False`
switch the hard limits and the similarity surface off; they exist to show what each constrains, and a study leaves
them on.

## 4. Read the membership and the parent

`membership` is each placement's share of the year subsamples whose domain holds it. The parent is the GEV fitted to
the domain's regional L-moment ratios, as growth factors of the index storm with 90 % bounds from simulated regions
that carry the sites' dependence: the domain's sites one basin side apart, joined by a t copula
(`parent["simulated_sites"]`, `parent["spacing_km"]`, `parent["copula"]`, `parent["freedom"]`). `homogeneity` holds $`H_1`$, $`H_2`$, $`H_3`$, the goodness-of-fit $`Z`$ and the count of
discordant sites of the domain, and `screen` the same of the whole candidate region.

```python
print("always in:", int((result.membership >= 1.0).sum()), "sometimes in:", int((result.membership > 0).sum()))
print("AEP", result.parent["aeps"])
print("growth", np.round(result.parent["growth"], 3))
print("90 % bounds", np.round(result.parent["lower_90"], 3), np.round(result.parent["upper_90"], 3))
print("H1", round(result.homogeneity["h1"], 2), "discordant sites", result.homogeneity["discordant"])
```

## 5. Hand the domain on

`result.region` is a `ValidPlacementRegion` built from the kept placement indices, ready for a catalog and
`ResponseKernels`; it is never re-derived from a polygon. `record` writes the build as the plain dictionary a report
reads (`stochastics.domain-build` 2.0, strict JSON: every non-finite number is `null`), with outlines in longitude
and latitude, the barriers, the candidates, the ladder, the edges, the parent, the search read against itself
(`selection`), what the level was read on (`similarity.level`, `normal_grid`), the membership counts and the SHA-256
of the placement set.

```python
import json

from stochastics.domain.grow.build import record

document = record(result, placements, basin="example", watershed=watershed, series="synthetic daily depths",
                  years=(1990, 2009))
text = json.dumps(document, allow_nan=False, sort_keys=True)
print(document["domain"]["placements"], document["domain"]["placements_sha256"][:12])
```

The same `Settings` with the same `master_seed` give a byte-identical record.

## Score another domain on the same footing

`stochastics.domain.grow.diagnostics.diagnose` reads any placements of a prepared layout with GROW's measures, so a SLAM
or hand-drawn domain can be set beside the grown one: the placements across a hard barrier, $`H_1`$ to $`H_3`$ and the
discordant sites, each characteristic's distance from the basin in tolerances, the normalization ratios, the
effective number of independent sites and a trend test.

```python
from stochastics.domain.grow.build import prepare
from stochastics.domain.grow.diagnostics import diagnose, placements_in_polygon

prepared = prepare(placements, sites, 36.0, settings)
hand_drawn = placements_in_polygon(placements, watershed.buffer(15000.0))
scored = diagnose(prepared, hand_drawn)
print(scored["across_hard_barrier"]["placements"], round(scored["homogeneity"]["h1"], 2), scored["similarity"]["width"])
```

## Checking the rule on planted worlds

`stochastics.domain.grow.synthetic_env` builds worlds whose truth is known: a basin, a hard barrier, a storm record with
spatial dependence, and a planted difference (a step in the L-CV, the season, the storm width or the level beyond a
radius or across a soft barrier). Every record is a sample of one law, so the truth of the growth curve is known
in closed form. `python -m stochastics.domain.grow.synthetic_env --preset <name> --out <folder> --replicates 2000
--step-replicates 500 --workers 8` runs every arm of a preset (the homogeneous arm on every record, the others on
the first 500), resuming a folder it already started, and writes `score.json`: how often the domain holds the
basin, stays inside the wall, keeps a homogeneous region whole and agrees between two lattices, how close its
growth factor is with a planted difference in the region, and how the parent's growth factors and bounds compare
with the truth. Each graded line is a test whose null hypothesis is that the requirement fails. The coverage of the
parent's bounds is graded on its own (`graded.bounds`), apart from the lines on the domain. The [technical reference](../technical-reference/grow-domains.md) gives the results.

## In a study

A storm-transposition study names its domain method in its options (`stochastics.recipe.options`, section
`domain`): `user` (the study's own polygon), `slam` or `grow`. A grown domain names its barriers, the widest first
(the search grid is planned on it):

```json
{"domain": {"method": "grow",
            "experimental": true,
            "grow": {"barriers": [{"layer": "wbd/WBDHU4.shp", "field": "huc4", "kind": "hard",
                                   "codes": ["1708", "1709", "1710", "1711"]},
                                  {"layer": "ecoregions/level3.shp", "field": "US_L3CODE", "kind": "soft",
                                   "codes": ["2"]}],
                     "ratio_cap": 1.25,
                     "normalized": true}}}
```

`experimental: true` is the opt-in: without it the study is refused with the method's status, and with it the domain
record says `experimental: true`. A placement must lie inside every hard barrier, so each barrier names the units on
the basin's side. A relative
`layer` is read beside the study file. The study's domain step reads the level on the grid the catalog will be
normalized by (`normal_grid.source`), over the whole search area: NOAA Atlas 14 at the study's duration and return
period where it covers the placements within the barriers, otherwise the record's mean annual maximum by cell. A
study with `normal_grid.source: none` holds raw depths, and its domain is built on them. The record names the grid
read (`normal_grid`). The step reads no elevation.

`GrowSettings.to_build_settings()` returns the `Settings` above. The settings and their defaults are in section 3
of the technical reference.
