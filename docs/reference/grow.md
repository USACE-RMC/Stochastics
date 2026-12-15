# GROW transposition domains

`stochastics.domain.grow` grows a transposition domain outward from a basin (GROW, homogeneous region growth). Hard
barriers and a cap on the normalization ratio set limits no placement passes. Inside them, a placement is a candidate
when its storms are like the basin's in season, width, wettest-day share and level. The candidates join in the order
a region of influence takes them, and the nested regions of that order are tested with Hosking and Wallis's
heterogeneity measure `H1`. The domain is the largest region with `H1` below 1. `build` runs the rule on the record
and on subsamples of whole water years, and fits the regional parent on the domain. The walkthrough is the guide
[Growing a transposition domain](../guides/grow-domains.md); the formulation, assumptions and verification are on the
technical reference page [GROW transposition domains](../technical-reference/grow-domains.md).

GROW is experimental: its verification did not qualify it for general use. A study refuses `domain: {method: grow}`
unless it opts in (`experimental: true`) and labels the products `"experimental": true`; the functions of this module
run without the opt-in.

| Module | What it holds |
|---|---|
| `barrier` | a barrier's units read from a vector layer, cleaned into a closed `Polygon`; ecoregion labels for reporting |
| `layout` | every placement with its spill share across the hard barrier, the region within the walls, geodesic distances, sectors, the reference disc, the placement export |
| `exceedances` | the exceedance tables of the lattice sites, annual maxima, and the L-moment and growth-factor kernels |
| `similarity` | the tolerances, each site's distance from the basin by storm characteristic, the order of joining and the thinning of a region's test sites |
| `homogeneity` | Hosking and Wallis's discordancy, heterogeneity and goodness-of-fit measures with correlated sites; the regional growth curve and its simulated bounds |
| `build` | the settings, `prepare`, `rule`, `evaluate`, `build` and the report `record` |
| `diagnostics` | any domain, grown or drawn by hand, scored on the same measures; polygons and regions as placements |
| `synthetic_env` | a synthetic layout, storm record and planted differences, and the driver that runs and scores the verification lines |

The statistics need the `geo` extra only where a barrier is read or an outline is written (shapely, pyogrio,
pyproj). The L-moments, fits and random draws of the homogeneity tests come from RMC.Numerics.

::: stochastics.domain.grow
    options:
      members: false

::: stochastics.domain.grow.barrier

::: stochastics.domain.grow.layout

::: stochastics.domain.grow.exceedances

::: stochastics.domain.grow.similarity

::: stochastics.domain.grow.homogeneity

::: stochastics.domain.grow.build

::: stochastics.domain.grow.diagnostics

::: stochastics.domain.grow.synthetic_env
