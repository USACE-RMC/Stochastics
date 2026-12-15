# The Nonparametric SST Report

`stochastics.study.report` turns a storm-transposition study's report tables into one HTML page. A template reads tables
and a basin setup; it makes neither. No engine and no network are needed, and the same tables give the same bytes. The
study's rainfall steps write the tables: `python -m stochastics.study.sst_run STUDY.json` runs them from a study file, then
the `report` step (`stochastics.study.sst_steps.report`) draws the page. The walkthrough is the guide
[The Nonparametric SST Report](../guides/sst-report.md).

```{ .python notest="reads a machine-local study folder" }
from pathlib import Path

from stochastics.study.report import nonparametric_sst
from stochastics.study.report.nonparametric_sst_rules import CheckSettings
from stochastics.study.sst import SstRecipe

page = nonparametric_sst.build_report(Path("my-basin"), SstRecipe(storm_law="exposure"), settings=CheckSettings())
Path("report.html").write_text(page, "utf-8")
```

`build_report` returns a complete document. What a hosting page needs in its head goes in through `head=`.

## The study file's options

The study file, its options, the count laws, the catalog limits and the parents are on the reference page
[Study runs](study.md). The study keeps the file's `checks` block as written; `sst_run.load_study` and the `report` step
read it into `nonparametric_sst_rules.CheckSettings`. The page's Run setup lists every setting in force, `(default)` where
it is the default and `routed runs only` where the rainfall path does not read it.

## The verdict

Each diagnostic grades `pass`, `warn` or `fail`. A check whose table is missing grades `na`, and `verdict`
reads the page's banner from the counts:

| Banner | When |
|---|---|
| Red, Not ready for production | Any check failed |
| Amber, Not fully assessed | No check failed, and any check is `na`, or no check was made; it names the count |
| Amber, Ready with review | No check failed, every check was made, and some warned |
| Green, Ready for production | Every check was made and passed |

Thresholds are `CheckSettings` fields, as (warn, fail) pairs; `CheckSettings.from_file` reads overrides from
JSON and refuses an unknown name, a value that is not two numbers, and limits in the wrong order.

## Grading against the SST's own years

A record of a few decades is one sample of its years, so a fixed bar on its difference from the SST mostly grades sampling noise.
The checks that compare the SST with its own record are read instead against the same statistic on draws of as many years from the
SST's simulated year maxima.

**The null draws.** The `tables` step draws them (`null_checks.csv`, `stochastics.study.sst_steps.null_checks`):
- one matrix of year indices serves every check and every scale, so the dependence among them is the SST's own;
- the matrix has its own stream of the study's seed, so the field test in `gof.csv` keeps its draws.

**Multiplicity.** A check over several scales is one family, graded by min-p in the single-step form of Westfall and Young (1993):
- each scale's p is its share of draws at least as extreme;
- the family's p is the share of draws whose smallest scale p is at most the record's.

The graded checks, each with low p bad and limits (0.10, 0.05):

| Check | Statistic | Null |
|---|---|---|
| `rate-depth-shape` | The binomial deviance, at the basin, of a sample's share of years above its own Weibull depths at AEP 0.5, 0.2 and 0.1 from the SST's exceedance at those depths; the record and every draw are each read at their own depths | The draws |
| `subbasin-conformance` | The Anderson–Darling distance of the record's annual maxima from the SST's annual-maximum law, at the basin and every sub-basin | The draws, one family by min-p |
| `season` | The record's seasonal counts of storms deeper than 2 in against the SST's seasonal shares (the overall rate divided out), Pearson's X² over the record's count dispersion at the basin | χ² with one fewer degree of freedom than the seasons the SST visits |

Other changes to how checks are read:
- `dispersion` flags only when the record's chi-square test of its counts is significant (p < 0.05).
- `pet-dates` reads each season's difference as a percent of the year's mean PET.
- `grid-stability` halves the spread between the odd and even years' grids, which reads the full record's noise.
- Under an Atlas 14 normal grid, the Atlas 14 checks are titled "not independent", since the SST is normalized to Atlas 14.

These checks are shown for information only. Each either repeats the evidence of the graded checks above, or has no null that the
simulated year maxima can give:
- with the rate-and-depth-shape check: `anchors`, `rate-methods`, `shape`, `gev-line` and `storm-rain`;
- with the sub-basin conformance check: `basin-slope`, `subbasin-bias`, `subbasin-spread`, `fit` and `scales-poor`;
- no null yet: `rain-per-inch` and `correlation`, which need storm-level draws, and `scales`, a binomial of the scales whose 90 % rate-ratio interval excludes the basin's rate (each missing with chance 0.1), which takes scales that share storms as independent; it is left out when the rate table holds the basin alone;
- a regional estimate, not a record: `arf-nureg`, the largest difference at the basin and gage scales between the record's ARF and the NUREG/CR-7271 factor the screening analysis reduces with (`arf_nureg.csv`); it is left out when the table is absent.

## The basin setup

`basin_setup.json` beside the tables (or a `BasinSetup`, `stochastics.study.setup.BasinSetup`, passed in) holds the basin's facts:

| Key | Required | Meaning |
|---|---|---|
| `basin` | yes | The basin's full name |
| `short_name` | yes | The name in the page title |
| `record` | yes | The reference record's name |
| `record_period` | yes | Its period, as shown |
| `record_years` | yes | Its length in years; every "N years" on the page comes from here |
| `regions` | no | Named regions, a name to a scale |
| `cell_km` | no | The width of a catalog cell, km. Without it the page says "cell" with no size |
| `lattice_stride` | no | Catalog cells between neighbouring domain-map sites. Without it the stride is read from `domain_map.csv` |

## The table contract of the Nonparametric SST Report

The tables are UTF-8 CSV files in `sst/rainfall/` under the data folder. Lines that start with `#` are
provenance. Column suffixes state units: `_in` inches, `_mi2` square miles, `_km` kilometres, `_f`
degrees Fahrenheit, `_years` years. The template writes those units as they are, so a table in other units
needs other labels.

Names used across tables:

- `variant`: a run's measure: `<grid>-qc`, with `-l<rate>` for a fixed rate or `-counted` for the counted rate,
  and `source-qc` for no normalization. `por` is the record.
- `law`: `seasonal` or `exposure`; empty on a record row.
- `scale`: `BA` for the basin average, a gage scale, a sub-basin, or `Point` for one cell.
- `DEPTH_CLASSES`: storm depths at 2 and 3 in. Tables that count storms hold these depths.
- `SEASONS`: `DJF`, `MAM`, `JJA`, `SON`. `source`, `region`, `season` and `field` key the meteorology tables;
  `region` is the scale.

`curves.csv` is required: it says which measures exist, and a recipe with no measure is refused.
Every other file is optional. A table, row or season that is absent leaves its metric out, which grades
that check `na`, and leaves its section off the page.

### Frequency

| Table | Columns | Meaning |
|---|---|---|
| `curves.csv` | `variant, law, scale, aep, depth_in` | The frequency curves. A `# curve:` line may state `bin <width> in` |
| `bands.csv` | `variant, law, scale, aep, lower_in, upper_in` | The 90 % Beta range of the effective record along the full curve, read back through the curve as depth; or, under `bootstrap` or `jackknife`, the catalog limits a `# band: limits:` line names. Every SST limit on the page comes from it |
| `parent.csv` | `kind, scale, aep, depth_in, lower_in, upper_in` | A parent's annual law at the basin, with its 90 % range; the page's parent section, which no check reads |
| `parent.json`, `limits.json`, `arrivals.json` | JSON | The resolved parent's record, the catalog limits' record, and a count law other than Poisson; copied into `run_inputs.json` |
| `erl.csv` | `years, placements, rho, tau2, v, h, erl_years, dependence_years, ceiling_years, lower_years, upper_years, detrended_years` | One row: the effective record length and its terms. The rounded `erl_years` is reported as the n of the range; absent, the page uses the record's years and leaves the section out |
| `erl_radial.csv` | `radius_km, placements, rho, h, erl_years, dependence_years` | The measure read outward from the basin; a blank radius is the whole domain |
| `anchors.csv` | `variant, law, scale, aep, sst_in, por_in, ratio` | SST and record depth at anchor AEPs, among them 0.5, 0.2, 0.1 and 0.04 |
| `por_ams.csv` | `scale, year, ams_in, ams_found_in, month` | The record's annual maxima, corrected and as found |
| `scales.csv` | `scale, gage, subbasin, area_mi2` | One row per sub-basin of a scale; a sub-basin is a name of `por_ams.csv` that is not a `scale` here. Sets every area |
| `gof.csv` | `variant, law, scale, ks, ks_p, ad, ad_p, inside_band` | Fit by scale. A `# field:` line holds JSON of `variant/law` to `sites_below`, `sites`, `field_p`, `null_median` |
| `null_checks.csv` | `variant, law, check, scale, observed, null_p05, null_p50, null_p95, p, p_family` | The checks graded against draws of the SST's own years ([above](#grading-against-the-ssts-own-years)): `shape` at the basin, `subbasins` at the basin and every sub-basin |
| `summary.csv` | `variant, law, scale, area_mi2, por_max_in, por_max_year, sst_max_in, por_point_max_in, sst_point_max_in` | Maxima and ceilings |
| `tcap.csv` | `variant, law, scale, area_mi2, p_hit, t_cap_point_years, t_cap_weighted_years` | Return-period caps |
| `run_settings.csv` | `variant, law, storms, placements, duration_hours, record_years, lambda_per_year, weight_min, weight_max` | The run's facts. `duration_hours` sets every duration on the page; without it the page says "storm depth" |

### Conformance

| Table | Columns | Meaning |
|---|---|---|
| `atlas14.csv` | `scale, aep, point_in, point_lower_in, point_upper_in, arf, mean_in, lower_in, upper_in` | Atlas 14 averaged over each scale, with its 90 % limits, and the same curves reduced by `arf`. A `# source:` line names the dataset. Without it the part keeps its text and shows no curves |
| `arf_fit.csv` | `aep, c, a0_mi2, rmse, scales` | The curve `min(1, 1 - c log10(A / A0))` that reduces Atlas 14, A in mi² |
| `arf_nureg.csv` | `scale, area_mi2, aep, duration_hours, family, region, aorc_arf, nureg_arf, difference` | The record's ARF against the NUREG/CR-7271 factor at each scale above 10 mi², for information (`atlas14.nureg_comparison`), written by the `arf_nureg` step, which needs no Atlas 14 file; a `# na:` line gives the reason when no comparison applies |

### Meteorology and season

| Table | Columns | Meaning |
|---|---|---|
| `rain_volume_<variant>.csv` | `source, depth_above_in, storms_per_year, inches_per_year` | Rain in basin storms; `source` is `por` or `sst_<law>` |
| `met_quantiles_<variant>.csv` | `source, region, season, field, percent, value` | Percentiles of `t7`, `t28`, `pet7`, `pet28`, seasons and `All`. Sources: `por_storms`, `por_climate`, `same_dates`, `sst_all_<law>`, `sst_deep_<law>` |
| `met_density_<variant>.csv` | `source, region, season, field, value, density` | Densities of the same statistics |
| `met_monthly_<variant>.csv` | `source, region, month, t7_f, t28_f, t28_sd_f, pet7_in, pet28_in, weight` | Monthly means |
| `season.csv` | `variant, law, depth_above_in, month, per_year` | The storm rate by month |
| `timing.csv` | `source, storms, peak_24h_share_p25, peak_24h_share_p50, peak_24h_share_p75, peak_hour_share_p50` | Rain concentration; sources include `por` and `catalog, median placement` |

### Structure and the domain

| Table | Columns | Meaning |
|---|---|---|
| `structure.csv` | `variant, law, subbasin, area_mi2, ratio` | Mean sub-basin depth per basin inch |
| `correlation.csv` | `variant, law, kind, a, b, distance_km, r` | Intersite correlation; `kind` is `ams` or `event`. A header line may state `<N> seeded Poisson years` |
| `correlation_fits.csv` | `variant, law, kind, c, length_km, rmse, mean_r` | The exponential fits |
| `arf.csv` | `variant, scale, aep, arf` | Areal reduction factors |
| `lmoments.csv` | `variant, law, scale, l1, l_cv, t3, t4, discordancy` | L-moment ratios |
| `homogeneity.csv` | `band, sites, mean_ams_in, l_cv, t3, t4, mean_day, discordant_share, h1` | Heterogeneity by distance band |
| `domain_map.csv` | `row, column, in_domain, distance_km, mean_ams_in, l_cv, l_skew, mean_day, concentration`, and `atlas14_100_in`, `aorc_2_in`, `aorc_mean_in` where present | One row per lattice site; `in_domain` is 1 for a site in the domain |
| `grid_stability.csv` | `grid, grid_rms_percent, basin_rms_percent, curve_spread_median, curve_spread_max, lambda_spread` | The odd and even years' grids |
| `gis/map.json` | `subbasins`: name to rings; `gages`: `site`, `label` | Under the data folder, not `sst/rainfall`. The ratio map, and gage names |
| `domain_build.json` | The GROW record of `stochastics.domain.grow.build.record` (`stochastics.domain-build` 2.0), as the `domain` step and `stochastics.study.sst_steps.grow_domain.run` write it: `basin`, `domain` (`placements`, `area_km2`, `accepted`, GeoJSON `outline`), `envelope`, `settings` (`share`, `normalized`, `ratio_cap`, the tolerances, `h_accept`, `h_envelope`, `homogeneity_simulations`, `smoothing_areas`, `subsample`, `lattice_km`), `candidates`, `years`, the `ladder` of regions tested (`sites`, `share`, `tested`, `h1`, `h2`, `h3`, `discordant`) and `edges` by direction (`sector`, `set_by`, `frontier`, `edge_km`); optionally `previous`, `barrier` and `soft_barrier` (`units`, each with `layer`, `field`, `codes`, `buffer_km` and `scope`, and an `outline`), `spill`, `parent`, `homogeneity`, `selection` (`worlds`, `whole_kept`, `cut_p`, `h1_selected`: the domain's `H1` read against the search), `similarity` (its `level` says what the level was read on), `normal_grid` (`grid`, `statistic`), `membership` and `series`; both writers add the method's `qualification` and `experimental` | How the transposition domain was grown, its map, what set each direction's edge, every region tested and the regional growth factors. A record without `edges` or `ladder` (the record of an earlier rule) or missing a named part leaves the section out |
| `run_inputs.json` | `watershed`, `subbasins`, `subbasin_field`, `domain`, `catalog` (`file`, `storms`, `duration_hours`, `separation_hours`, `selection`) | Under the data folder, beside `basin_setup.json`; the `report` step writes it. The basin inputs and the catalog's own record of its selection in Run setup |

### Arrival rate

| Table | Columns | Meaning |
|---|---|---|
| `lambda_anchors.csv` | `variant, law, anchor_t_years, anchor_depth_in, severity, lambda_t_per_year, in_set` | The rate implied at each anchor; `in_set` is `True` for the anchors of the calibration, which set every return period the page names |
| `lambda_scales.csv` | `variant, law, scale, g6, g6_ratio, ratio_p05, ratio_p95, mle, mle_p05, mle_p95, shape_p` | The rate by scale: `g6` is the calibrated rate, `mle` the storm-count rate |
| `rate_curves.csv` | `variant, law, scale, depth_in, per_year` | Storms a year above a depth |
| `por_storm_counts.csv` | `scale, depth_above_in, water_year, storms` | The record's yearly counts |
| `dispersion.csv` | `scale, depth_above_in, mean, dispersion, p, none_observed, none_poisson` | Storm-count dispersion |

### Data QA/QC

| Table | Columns | Meaning |
|---|---|---|
| `qaqc_rules.csv` | `rule, severity, identified, corrected, storms, largest_in` | What each rule found. The section needs this table |
| `qaqc_checks.csv` | `check, result, detail` | `result` is `pass`, `corrected`, `warning` or `fail` |
| `qaqc_storms.csv` | `storm, storm_date, errors, warnings, largest_found_in, largest_after_in` | Storms with a finding |
| `qaqc_totals.csv` | `storm, storm_date, row, column, found_in, written_in, neighbour_median_in, ratio` | Storm totals the isolated-total rule corrected (`qaqc.total_isolated` `correct`); absent when none was |
| `qaqc_effect.csv` | `scale, aep, found_in, corrected_in, change_percent` | The corrections' effect; `aep` 0 reads the deepest pair |
| `record_patch.csv` | `stamp, subbasin, found_in, written_in` | Corrections to the record |
| `qaqc_settings.json` | `settings`: name to value | The properties of the QA/QC step |
| `normal_grids.json` | `spikes_replaced`: year to count | Cell-years replaced in the record's maxima |

## API

::: stochastics.study.report
    options:
      members: false

::: stochastics.study.report.nonparametric_sst

::: stochastics.study.report.nonparametric_sst_rules

::: stochastics.study.report.page

::: stochastics.study.report.checks

::: stochastics.study.report.tables

::: stochastics.study.report.charts

::: stochastics.study.report.early_exit

::: stochastics.study.report.pot_catalog

::: stochastics.study.sst_steps.report
