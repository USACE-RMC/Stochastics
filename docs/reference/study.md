# Study runs

`stochastics.study` holds a storm-transposition study (`sst_study.SstStudy`), the choices of its recipe and what the
rainfall path refuses of them (`sst`), the basin's facts (`setup.BasinSetup`), the runner (`sst_run`) and the
ordered steps (`sst_steps.STEPS`) that write the report tables and draw the page (`report`). The walkthrough is the guide
[Study runs](../guides/study-runs.md).

## The study file's options

`SstRecipe` is `stochastics.recipe.options.SstOptions`, the one schema of a study's options. A study file's `recipe` block holds one section per choice, and the study refuses, when it
loads, an unknown key, a value out of range, two settings that cannot run together, and the one option the
rainfall path does not run: the synthetic-year layouts `block` and `whole` of `arrivals.process` (its exact curves
lay no years). The `bootstrap` and `jackknife` limits run under every count law and both storm laws; each replicate
refits the count law and the seasonal weights on its own years (`uncertainty.count_law: refit`,
`uncertainty.selection_weights: refit`, the default) or holds them (`fixed-shape`, `fixed`: a conditional band). Every
section is optional, and the flat keys of earlier files (`"normal_grid": "aorc-mean"`, `arrival_rate`,
`storm_law`, `erl` and the rest) still read. A top-level `hamon_coefficient` sets
`recipe.temperature.hamon_coefficient`; `qaqc` and `checks` override the QA/QC properties and the thresholds;
`erl_measure` sets the seed and draw counts of the `erl` step's effective-record-length measure; `observation`
declares the catalog's complete observed years (`ObservationSettings`), which the catalog limits and a
`catalog-poisson-gpd` parent read; and `basin_index`, in inches, is the index of a `regional` parent. `met_record` names an hourly per-sub-basin
temperature record (the `.json` beside its `.npz`, the layout of `record_series`) that only the `meteorology` step
reads for the record's side of its temperature and PET tables, so naming it leaves every other step's digest in
place; without it the step reads `record_series`.

```json
{
 "name": "my-basin",
 "basin": {"basin": "My River", "short_name": "My River", "record": "AORC", "record_period": "1980-2024", "record_years": 45},
 "watershed": "gis/watershed.shp",
 "subbasins": "gis/subbasins.shp",
 "subbasin_field": "HUC12",
 "domain": "gis/domain.geojson",
 "data_dir": "${MY_BASIN_DATA}",
 "out_dir": "out",
 "recipe": {
  "domain": {"method": "user"},
  "critical_duration_hours": 72,
  "normal_grid": {"source": "default", "smoothing": "split-year"},
  "arrivals": {"rate": "calibrated", "process": "poisson"},
  "parent": {"kind": "none"},
  "storm_sampling": {"law": "seasonal", "harmonics": 2, "target_depth_in": 2.0},
  "temperature": {"mode": "co-transposed", "pet": "hamon", "hamon_coefficient": 0.0065},
  "initial_conditions": {"mode": "per-year", "window": "seasonal-kernel", "state_pool": {"pool": "all-days"}},
  "sampling": {"design": "exact", "rainfall": {"years": 20000, "seed": 20261030}},
  "catalog": {"selection": "groups", "per_year": 20, "separation_hours": 72},
  "uncertainty": {"method": "order-statistics", "erl": "computed"}
 },
 "qaqc": {"hourly_hard_limit_in": 15.0},
 "checks": {"field_p": [0.10, 0.05]},
 "erl_measure": {"seed": 2032, "splits": 60, "resamples": 150, "jackknife": 120}
}
```

The `erl_measure` block belongs to the study, not to the options schema: the options read an effective record
length (`uncertainty.erl`) and never estimate one, so `sampling.rainfall` refuses the measure's settings; the
`erl` step's measure is the study's diagnostic. Its keys and defaults are below.

!!! note "Provisional"
    The `erl` step's record length at H = 0, max(Y, Y / ρ̄_eff), is graded with the storm-rate interval on AEP 0.95 to
    0.05; the form with H, Y (1 − ρ + H) / (ρ (1 − ρ) + H), is not. What is and is not graded is on the technical
    reference page [Effective record length (provisional)](../technical-reference/effective-record-length.md).


| Key | Default | Meaning |
|---|---|---|
| `seed` | 2032 | The seed of the half splits, the year resamples and the jackknife |
| `splits` | 60 | The disjoint-year half splits behind the between-placement variance |
| `resamples` | 150 | The year resamples behind the at-site sampling variance |
| `jackknife` | 120 | The delete-d jackknife draws behind the interval |

A study file that still sets `erl_seed`, `erl_splits`, `erl_resamples` or `erl_jackknife` under
`recipe.sampling.rainfall` is refused when it loads, and the message names each key's place in `erl_measure`;
nothing is moved silently. The block enters the `erl` step's digest only when it differs from the defaults.

The watershed is a GeoPackage, a GeoJSON file or a shapefile; the sub-basins a folder of `<name>.geojson`
files, or one polygon file whose `subbasin_field` (default `name`) labels each feature. What the rainfall path
does with each section:

| Section | Rainfall path |
|---|---|
| `critical_duration_hours` | The measure's window, the record's sums and storms, the AORC stack and grids, and the Atlas 14 grid and curves. A duration longer than the catalog's blocks, or one the Atlas 14 file does not hold, is refused; the GHCN reference, of 3-day sums, runs at 72 hours only |
| `normal_grid` | The source and return period of the grid (`atlas14-<years>`, `aorc-<years>` such as `aorc-2` or `aorc-10`, or `aorc-mean`, each cell's mean annual maximum: the index-flood index, which records no AEP), and a stated smoothing width in place of the split-year test |
| `arrivals` | `calibrated`, `fixed` (measure `-l<rate>`) or `counted` (measure `-counted`); `process` the count law every curve is read through (below) |
| `parent` | A parent's annual law beside the basin's curve, `parent.csv` (below); no check reads it |
| `storm_sampling` | The law, and the seasonal weight's harmonics and matched depth |
| `temperature` | `none` skips the meteorology step; PET `none` computes no PET; the Hamon coefficient |
| `sampling.rainfall` | The seeds and draw counts of the sampled tables (the effective record length's are `erl_measure`'s) |
| `uncertainty` | A stated `erl`; `method` `storm-rate` (the default) or `annual-beta` (`order-statistics`), which is not qualified (over-covers) on the coverage cards ([research record](uq.md#sst-uncertainty-coverage-research-record)); `bootstrap` or `jackknife` (with `experimental`) in place of the interval (below) |
| `domain` | `user` rasterizes the polygon; `slam` and `grow` are built by the `domain` step. `grow` is experimental (it fails a line of [its verification](../technical-reference/grow-domains.md#5-verification)) and is refused without `domain.experimental: true` |
| `initial_conditions`, the rest of `sampling`, `catalog` | Shown in Run setup; routed runs |

### Count laws

With iid marks and a yearly storm count of generating function G, the annual maximum at a scale is
P(M ≤ x) = G(1 − S(x)), S the per-storm survival of the (storm, placement) pairs, so AEP(x) = 1 − G(1 − S(x)).
`arrivals.process` `poisson` is G(s) = exp(−λ(1 − s)), and its tables are the bytes they were before count laws.
Every other law is a model of `stochastics.transposition.arrivals` that
`stochastics.recipe.study.resolve_arrivals` fits to the record's basin storms (`climatology/basin_storms.csv`
over the study's water years), with its shape kept and its mean calibrated; `sst_steps.links.AnnualLink` reads it:

- **The curves, the band's read-back, the record's probability transform and the L-moments** take the law's
  `annual_aep` at each bin edge.
- **The G6 rate** of each anchor is the mean at which the law puts the record's anchor depth at AEP 1/T. The
  negative-binomial, binomial and empirical links read S only through λS, so that mean is c_T / S(Q_T) with
  c_T = `anchor_mean(T, 1)`, which is `anchor_mean(T, S(Q_T))` itself. The binomial and empirical laws only thin
  their record: a rate above the record's mean count (the binomial's trials) cannot be held and is refused.
- **The water-year-coupled law** ties a year's storms of each basin depth class (boundaries 2 and 3 in,
  `links.COUPLED_BOUNDARIES_IN`) to the activity of a record water year. Its link reads the survival split by the
  class of each pair's basin depth, S_c(x), which the measure tallies at every scale (`class_counts` of the
  measure's file) and which `annual_aep_conditional` reads. At the basin the split is the curve cut at the class
  masses, and the link is `annual_aep` itself; the measure's G6 rate is `anchor_mean` of the model at the
  catalog's class masses. The cells' point measure has no split, so `arf.csv` holds no SST rows under this law.
- **The synthetic years** of the measure (the intersite correlation of annual maxima and the null draws of the
  fit test) draw their counts from the law: an iid-mark law by its inverse CDF, the coupled law by thinning a
  dominating Poisson year with each draw's class activity.
- The sensitivity variant at RainyDay's 10 storms a year stays a Poisson law.

`arrivals.json` records the law (family and provenance); the tables' headers name it with a `count law:` line.

### Catalog limits

`uncertainty.method` `bootstrap` (`CompleteYearRainfallBootstrap`) or `jackknife` (`CircularYearRainfallJackknife`,
behind `uncertainty.experimental`) replaces the order-statistics band of `bands.csv` and `gof.csv`'s `inside_band`.
Both estimators read Stochastics' exact rainfall curve (`stochastics.uncertainty.exact_curve`), which
`sst_steps.limits` builds at each scale and storm law with a record from the measure's own pair depths (one more pass
of the catalog per grid), the catalog at the law's rate (with the seasonal weights under the seasonal law), the
recipe's count law and its observation history: every year of `observation.years` declared complete (water years by default, below). Each
pair carries its basin depth, which classes it for the water-year-coupled law and places it against the seasonal
threshold. The step checks each curve against the measure through the recipe's link (the same AEP at every bin edge
to 1e-12) before reading limits. The limits are 90 % two-sided: the 5 and 95 % points of 1,000 replicates' quantiles
of complete observed years at the `scale_catalog_rate` policy (read in one batch), or the jackknife's enforced
delete-5 limits. Each replicate reads the count law and the seasonal weights under the recipe's policies:

| Key | Values | Effect in each replicate |
|---|---|---|
| `uncertainty.count_law` | `refit` (default), `fixed-shape` | Refit the count law on the replicate's record years (`climatology/basin_storms.csv`), or hold its shape (a conditional band) |
| `uncertainty.selection_weights` | `refit` (default), `fixed` | Refit the seasonal tilt on the replicate's storms and dates, normalized over the mass above `storm_sampling.target_depth_in`, or hold the weights (conditional) |

The blocks are water years by default: `observation.start_month` (10, October; 1 for calendar years) starts each year,
and the record's storms are labelled by the same start month. `observation.observed_start` and
`observation.observed_end_exclusive` declare the archive's span; where it reaches into the year before the first or
after the last complete year of `observation.years`, that year is a partial year, resampled as a block weighing its
observed share. Both storm laws have limit rows in
`bands.csv`, whose `# band: limits:` line names the method, the count law and the policies. `limits.json` records the
method, its qualification, the policies, the history and each curve's fingerprint, and `run_inputs.json` records
`resolve_uncertainty`'s result for every method.

### Parents

`parent.kind` `user`, `regional` or `catalog-poisson-gpd` adds the annual law `stochastics.recipe.study.resolve_parent`
returns beside the basin's nonparametric curve: `parent.csv` holds it at every AEP of the curves' grid with the
order-statistics range of the effective record read back through it, and the page draws it in its own section. It
never enters the SST curve, its rate or a check. `regional` needs a grown domain (its regional ratios, which the
`domain` step keeps in `region.npz`) and the study's `basin_index`; `catalog-poisson-gpd` needs
`parent.experimental`, a threshold, and `observation.parent_assumptions`, the declared observation law
(`stochastics.uncertainty.uq.make_rainfall_parent_assumptions`). Splicing a parent into the curve's tail belongs to
the parametric design.

The page's Run setup lists every setting in force, `(default)` where it is the default and `routed runs only` where the
rainfall path does not read it.

## API

::: stochastics.study

::: stochastics.study.setup

::: stochastics.study.sst

::: stochastics.study.sst_study

::: stochastics.study.sst_run

::: stochastics.study.relocate

::: stochastics.study.sst_steps

::: stochastics.study.sst_steps.archive_pass

::: stochastics.study.sst_steps.atlas14

::: stochastics.study.sst_steps.bootstrap

::: stochastics.study.sst_steps.catalog

::: stochastics.study.sst_steps.catalog_build

::: stochastics.study.sst_steps.climatology

::: stochastics.study.sst_steps.common

::: stochastics.study.sst_steps.day_cube

::: stochastics.study.sst_steps.domain

::: stochastics.study.sst_steps.erl

::: stochastics.study.sst_steps.forcing

::: stochastics.study.sst_steps.gage_reference

::: stochastics.study.sst_steps.geometry

::: stochastics.study.sst_steps.ghcn

::: stochastics.study.sst_steps.grids

::: stochastics.study.sst_steps.grow_domain

::: stochastics.study.sst_steps.hour_pass

::: stochastics.study.sst_steps.kernels

::: stochastics.study.sst_steps.limits

::: stochastics.study.sst_steps.links

::: stochastics.study.sst_steps.measure

::: stochastics.study.sst_steps.met

::: stochastics.study.sst_steps.normal

::: stochastics.study.sst_steps.normalized_catalog

::: stochastics.study.sst_steps.parametric

::: stochastics.study.sst_steps.parent

::: stochastics.study.sst_steps.pot_build

::: stochastics.study.sst_steps.pot_fit

::: stochastics.study.sst_steps.pot_ladder

::: stochastics.study.sst_steps.pot_score

::: stochastics.study.sst_steps.pot_series

::: stochastics.study.sst_steps.pot_stamps

::: stochastics.study.sst_steps.pot_tools

::: stochastics.study.sst_steps.qaqc

::: stochastics.study.sst_steps.record

::: stochastics.study.sst_steps.search_grid

::: stochastics.study.sst_steps.site_pot

::: stochastics.study.sst_steps.stack

::: stochastics.study.sst_steps.tables

::: stochastics.study.sst_steps.temperature_record
