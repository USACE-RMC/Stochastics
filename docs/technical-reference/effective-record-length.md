# Effective record length

!!! note "Status"
    The `erl` study step (`stochastics.study.sst_steps.erl`, arithmetic in `stochastics.uncertainty.erl`) estimates
    the effective record length (ERL) of a storm catalog with the pooled-exceedance dispersion $`\bar\rho_\mathrm{eff}`$
    and reports two values: the record at $`H = 0`$, which the intervals read by default, and the form with the
    heterogeneity penalty $`H`$. **What is graded:** with the storm-count rate interval and its overlap curve, the
    $`H = 0`$ record covered 87 to 93 % on average over AEP 0.95 to 0.05 at 20 of 21 synthetic parents and at the three
    study basins (the coverage cards of section 6; the one miss read 79.8 % against an 80 % floor). **What is
    not graded:** the form with $`H`$; the measure read on each world's own catalog rather than once on its parent; $`c`$
    and the overlap curve out of sample; and every AEP outside 0.95 to 0.05. The measure is labelled *provisional*
    until those are graded.

The ERL answers one question: how many years of independent annual record a storm catalog is worth. It is one lumped
number in years per domain, which every sub-basin inherits; it is never a return-period or quantile-specific record
length. In a study whose `uncertainty.erl` is `computed`, it is the $`n`$ of the interval around the SST curve. Everywhere
else in the package the ERL is an input: the post-processor and its intervals take it and never estimate it.

## 1 Mathematical formulation

Let $`Y`$ be the record's complete years, $`F_i(z)`$ storm $`i`$'s share of the curve's placements whose depth exceeds $`z`$,
and $`X_t(z) = \sum_{i \in t} w_i F_i(z)`$ record year $`t`$'s sum over its storms ($`w_i = N q_i`$, $`q_i`$ the storm's mass
under the storm law and $`N`$ the storms; $`w_i = 1`$ when every storm is equally exposed). A year with no storm reads 0.

```math
\rho_\mathrm{eff}(z) = \frac{\mathop{\mathrm{Var}}_t X_t(z)}{\mathop{\mathrm{E}}_t X_t(z)}, \qquad
\bar\rho_\mathrm{eff} = \sum_{k=1}^{7} w_k\, \rho_\mathrm{eff}(z_k), \qquad (1)
```

with $`z_k`$ the curve's depth at AEP 0.95, 0.9, 0.8, 0.5, 0.2, 0.1 and 0.05 and $`w_k`$ the trapezoid weights
0.028, 0.083, 0.222, 0.333, 0.222, 0.083, 0.028 (0.025, 0.075, 0.2, 0.3, 0.2, 0.075, 0.025 over 0.9). A level no storm
exceeds reads $`\rho_\mathrm{eff} = 1`$. The two record lengths are

```math
\mathrm{ERL}_0 = \max\!\left(Y, \frac{Y}{\bar\rho_\mathrm{eff}}\right), \qquad
\mathrm{ERL}_H = Y \, \frac{1 - \rho + H}{\rho \, (1 - \rho) + H}, \quad \rho = \min(1, \bar\rho_\mathrm{eff}). \qquad (2)
```

| Symbol | Meaning |
|---|---|
| $`Y`$ | The record's complete years |
| $`\bar\rho_\mathrm{eff}`$ | The pooled-exceedance dispersion, equation (1) |
| $`v`$ | At-site sampling variance of L-CV, by year resampling, averaged over placements |
| $`\tau^2`$ | Between-placement variance of L-CV: the covariance across placements of L-CV in disjoint halves of the years, floored at 0 |
| $`H`$ | $`\tau^2 / v`$, the spread of the storm law in units of at-site sampling variance |
| $`c`$ | The curve's storm rate over the catalog's: $`\lambda Y_e / N`$ when every storm is exposed $`Y_e`$ years |
| $`\kappa(z)`$ | The overlap curve, $`\mathop{\mathrm{E}}[F^2] / \mathop{\mathrm{E}}[F]`$ over the storms whose deepest placement exceeds $`z`$ |

**Why $`\bar\rho_\mathrm{eff}`$.** An SST curve estimates the rate $`\Lambda(z) = \lambda\, S(z)`$ from every storm. Under
the storm-count rate interval (section 2), whose variance is $`c\,\Lambda / (n + 1)`$, the rate estimate's variance is
$`c^2 \mathop{\mathrm{Var}}(X)/Y`$, so the record that matches it is $`n = Y \mathop{\mathrm{E}}[X] / \mathop{\mathrm{Var}}(X) = Y / \rho_\mathrm{eff}`$. Independent placements reached one at a time give $`\rho_\mathrm{eff} \approx 1/K`$ and
$`\mathrm{ERL}_0 \approx K Y`$; storms that wet the whole domain give $`\rho_\mathrm{eff} \approx 1`$ and $`Y`$; over-dispersed
yearly counts give $`\rho_\mathrm{eff} \gt 1`$, and the record is $`Y`$ by the rule $`\mathrm{ERL} \ge Y`$.

**The form with $`H`$.** $`\mathrm{ERL}_H`$ is the error of the best mix of the at-site record (variance $`v`$) and the pool
(variance $`\rho v`$ and squared bias $`\tau^2`$), with the target exchangeable with the pool (after Matalas and Langbein
1962; Hosking and Wallis 1997). It was derived for $`\rho \in (0, 1]`$; a dispersion above 1 is read as 1 inside it, so it
reads $`Y`$ there, and at $`H = 0`$ it is $`\mathrm{ERL}_0`$ exactly.

**A domain that is the basin** has one placement: its record is $`Y`$ by rule, and its $`\bar\rho_\mathrm{eff}`$ (the
dispersion of that placement's yearly exceedance counts) is still reported.

## 2 The intervals that read it

`uncertainty.method` chooses the interval (`stochastics.postprocess.uncertainty.rate` and `.beta`):

- **`storm-rate`** (the default). At AEP $`p`$, with $`\Lambda_p = -\ln(1 - p)`$,
  $`\Lambda \sim \mathrm{Gamma}\big((n_p + 1)\Lambda_p / c,\ \text{rate } (n_p + 1)/c\big)`$, mean $`\Lambda_p`$ and variance
  $`c \Lambda_p / (n_p + 1)`$; the limits' AEPs are $`1 - e^{-\Lambda}`$ at its two-sided `level` points, read back through
  the curve. With the overlap curve $`n_p = n \bar\kappa / \kappa(z_p)`$, $`\bar\kappa`$ the weighted mean of $`\kappa`$ at the
  graded AEPs; outside AEP 0.95 to 0.05, `overlap_tail` `hold` holds $`\kappa`$ at the nearer graded end (the default) and
  `read` reads it on the catalog. Which is right is an open experiment. **The rare-level guard:** at a level with fewer than 40
  capable storms (storms whose deepest placement exceeds it), $`\kappa`$ is read at the deepest level no deeper than it that holds
  40, or at the shallowest level where none does; $`\bar\kappa`$ is the weighted mean of the values used. $`\kappa`$ is read once
  on the study's own catalog. The minimum of 40 was chosen on two study basins and has one independent test to come; it is a
  count of storms, not an effective sample size; pooling down is conservative only where $`\kappa`$ falls with depth; and AEPs
  rarer than 0.05 pool further from their own level. The guard read on the coverage cards on the study's own levels; here it
  reads the curve's depths at the band's AEPs (0.1 normal deviates apart). A Gamma law for a Poisson rate is the classical
  exact treatment of Poisson counts (Garwood 1936).
- **`annual-beta`** (`order-statistics` still reads as it). The annual non-exceedance probability at AEP $`p`$ is
  $`\mathrm{Beta}\big((n + 1)(1 - p), (n + 1)p\big)`$, the order-statistic law of $`n`$ annual maxima (Hutson 1999). An SST
  curve's rate is estimated from every storm, so this law over-covers the frequent AEPs by
  $`g(p) = p / \big((1 - p)(-\ln(1 - p))\big)`$, 6.3 at AEP 0.95.
  **Not qualified (over-covers).** It stays an option, but it is not the default and carries no coverage
  qualification. On the coverage cards, its
  nominal 90 % interval passed the 87 to 93 % gate on the synthetic footprint parents (C1, 9/9), on the cluster and combined parents of C2 and C2K, and at
  Kanawha in C2 and C2K. On the three basins'
  own 45-year catalogs (C4-L1) it passed Kanawha (87.5 %) and over-covered Duwamish (93.1 %) and Trinity (94.0 %). It
  over-covered all three basins given an exact GPD parent at $`n`$ years (C4-PAR, 97.7 to 98.5 %) and on real storm
  patterns with planted marks (C4-PAT, 93.6 to 96.4 %). Every failure is over-coverage. On C4-PAR and C4-PAT it is near
  100 % at AEP 0.95 and about 95 % mid-range; on C1 and at Kanawha it over-covers AEP 0.95 and under-covers the
  middle (81 to 89 %). At AEP 0.002 and 0.001 its limits are in effect one-sided. The storm-rate interval is confirmed in C1 (9/9) and C4-L1
  (3/3 basins, 43/43 sub-basins).

A parametric curve's band is `parent.band`: `refit` (simulate the parent's record of $`n`$ whole years, never below $`Y`$,
refit it at its threshold, `stochastics.uncertainty.parent_band`), `storm-rate` through the parent with $`c = 1`$ and no
overlap curve, or `annual-beta` (not qualified: over-covers, above). A routed curve reads the study's ERL and $`c`$ with no overlap curve (ungraded), times a
stated `response_erl_factor` in $`(0, 1]`$ for the runoff model's predictive uncertainty; the routed $`n`$ may fall below $`Y`$
and is recorded as the response record length, never as the ERL.

## 3 Numerical implementation

- **The exceedance pass** reads the curve's storm-by-placement depths once (`measure.scale_depths`, the resolved normal
  grid with the QA/QC corrections) and caches each storm's $`F`$ at every scale's depth at every AEP of the written curves
  and the seven graded AEPs (`erl-exceedance-<grid>-qc.npz`). $`\bar\rho_\mathrm{eff}`$ is read on the design basin's scale
  under the recipe's storm law; the storms outside the record's years stay in the curve and leave $`X`$. A storm counts in the
  calendar year its window starts, the catalog's observation-history year (the year the catalog bootstrap and jackknife resample
  by, and the year the coverage cards graded $`\rho_\mathrm{eff}`$ on).
- **$`H`$** reads the annual maximum at the design basin's support at every fifth valid placement on the recipe's normal
  grid (`erl-field-<grid>.npz`). The guard keeps the placements wet in at least 10 record years and skips a half split or
  resample that leaves a kept placement dry; `erl.csv` reports both counts. The interval in `erl.csv` evaluates
  $`\mathrm{ERL}_H`$ at $`\tau^2`$ plus and minus 1.645 standard errors of a delete-d jackknife.
- **Tables.** `erl.csv` carries $`Y`$, $`\bar\rho_\mathrm{eff}`$, whether the clamp bound, the basin rule, the guard's
  counts, $`\tau^2`$, $`v`$, $`H`$, both record lengths, `erl_years` (the one `uncertainty.erl_value` names, `h-zero` by
  default) and $`c`$. `erl_terms.csv` carries $`\rho_\mathrm{eff}`$ and $`\kappa`$ at the graded AEPs (terms, never record
  lengths) with the capable storms and the depth $`\kappa`$ was read at. `overlap.csv` carries $`\kappa`$ as read, the depth and value the
  guard used, $`\bar\kappa`$ and $`c`$ for every storm law and scale along the band's AEPs.
  `erl_radial.csv` keeps the superseded correlation reading by radius as a diagnostic; no interval reads it.

## 4 Parameters

| Key | Default | Meaning |
|---|---|---|
| `uncertainty.erl` | `computed` | The record length: computed by this step, or a stated number of years |
| `uncertainty.erl_value` | `h-zero` | Which computed record the intervals read: `h-zero` or `with-h` |
| `uncertainty.rate_c` | `computed` | The storm-rate interval's $`c`$, or a stated positive number |
| `uncertainty.overlap` | true | Whether the storm-rate interval reads the overlap curve (a nonparametric curve only) |
| `uncertainty.overlap_tail` | `hold` | $`\kappa`$ outside AEP 0.95 to 0.05: `hold` or `read` |
| `uncertainty.level` | 0.90 | The two-sided level of every interval |
| `uncertainty.response_erl_factor` | 1 | A routed curve's stated factor on the record length |
| `erl_measure.seed` | 2032 | Seed of the half splits, year resamples and jackknife behind $`H`$ |
| `erl_measure.splits` | 60 | Disjoint-year half splits behind $`\tau^2`$ |
| `erl_measure.resamples` | 150 | Year resamples behind $`v`$ |
| `erl_measure.jackknife` | 120 | Jackknife draws behind the interval on $`\mathrm{ERL}_H`$ |

$`Y`$ and the record lengths are in years; $`\bar\rho_\mathrm{eff}`$, $`\kappa`$, $`c`$, $`v`$, $`\tau^2`$ and $`H`$ are dimensionless
and the same in both unit systems.

## 5 Assumptions and limitations

- **Read once, on the catalog.** $`\bar\rho_\mathrm{eff}`$, $`c`$ and $`\kappa`$ are read once on the study's own catalog. The
  coverage cards read them once on each parent; the full estimator, reading them on each world's own catalog, is not
  graded.
- **One scalar per domain.** Sub-basins inherit the basin's ERL and read their own $`\kappa`$. On Trinity's 43 sub-basins
  the inherited 244 years over-cover (median 94.4 %, 1 of 43 inside 87 to 93 %), which is conservative.
- **Point-storm worlds.** On worlds of independent point storms $`\bar\rho_\mathrm{eff}`$ is near the hit probability by
  construction, so the record is near $`Y`$ over it (about 900 years at a hit probability of 0.05; the coverage cards read 1,138 to
  1,151 years there and passed). The measure reads what such a catalog holds; it is not a fault of the measure.
- **Tile inflation.** $`\bar\rho_\mathrm{eff}`$ reads the curve's own placements, so a twentyfold tile count does not
  enter it; $`H`$ still reads the stride-5 field.
- **$`H`$ is ungraded.** Grading it needs a planted-heterogeneity card with a known basin law. The coverage cards
  set $`H = 0`$, since resampling one parent assumes exchangeable placements.
- **The water-year-coupled count law** refuses the storm-rate interval; choose `annual-beta` (not qualified: over-covers) or `bootstrap`.

## 6 Validation

- **Arithmetic.** The three study basins' coverage-card values ($`\rho_\mathrm{eff}`$ by level, $`\bar\rho_\mathrm{eff}`$,
  $`\mathrm{ERL}_0`$, $`\kappa`$ to $`10^{-9}`$ relative; $`c`$ to $`10^{-12}`$) rebuild through the package from the coverage
  harness's pair caches; that check reads data built for the studies and runs with them, not in this suite. Hand-worked catalogs, the
  limiting cases, the basin rule and a density test (a fourfold denser lattice moves $`\mathrm{ERL}_0`$ by at most 2 %) are
  in `tests/uncertainty/test_erl.py`; the provisional measure's three committed `erl.csv` reproduce bit for bit through
  the moved functions (`tests/uncertainty/test_erl_migration.py`).
- **Coverage.** Coverage cards on synthetic parents and the three study basins, summarized in the status note above
  and tabulated in the reference page of `stochastics.uncertainty.uq`. Not confirmed by the frozen verdict rule of the
  final card, which needed all 21 parents to pass.

## 7 References

- F. Garwood, "Fiducial limits for the Poisson distribution," *Biometrika*, vol. 28, no. 3/4, pp. 437–442, 1936.
- J. R. M. Hosking and J. R. Wallis, *Regional Frequency Analysis: An Approach Based on L-Moments*. Cambridge,
  U.K.: Cambridge Univ. Press, 1997.
- A. D. Hutson, "Calculating nonparametric confidence intervals for quantiles using fractional order statistics,"
  *J. Appl. Stat.*, vol. 26, no. 3, pp. 343–353, 1999.
- N. C. Matalas and W. B. Langbein, "Information content of the mean," *J. Geophys. Res.*, vol. 67, no. 9,
  pp. 3441–3448, 1962.
