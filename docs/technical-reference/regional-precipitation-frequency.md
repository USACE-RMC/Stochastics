# Regional precipitation frequency from GHCN-Daily gauges

`stochastics.frequency.ghcn_regional.regional_curve` composes library steps that already exist:
`records.ghcn` for the gauge data, `frequency.regional` for the annual maxima and the
Hosking–Wallis analysis, and `frequency.curve` for the curve model. This page states every rule the
facade adds and the rules it inherits. The usage guide is
[Regional precipitation frequency](../guides/regional-precipitation-frequency.md).

## Notation

| Symbol | Meaning |
|---|---|
| $`D`$ | Duration in days, $`D \in \{1, 2, 3, 4\}`$ |
| $`N`$ | Number of gauges used |
| $`n_i`$ | Complete years of gauge $`i`$ |
| $`x_{i,j}`$ | Annual maximum $`D`$-day total of gauge $`i`$ in year $`j`$ |
| $`c_D`$ | Fixed-interval factor of duration $`D`$ |
| $`\ell_1^{(i)}, t^{(i)}, t_3^{(i)}, t_4^{(i)}`$ | Sample L-mean, L-CV, L-skewness and L-kurtosis of gauge $`i`$ |
| $`\mu`$ | Areal index flood |
| $`q(F)`$ | Regional growth curve |

## Mathematical formulation

**Duration.** The duration is $`24D`$ hours with $`D \in \{1,2,3,4\}`$. A sub-daily critical duration of 6 or
12 hours is replaced by 24 hours, with a notice (GHCN-Daily records one total per observer day; Menne et
al., 2012).

**Centroid and gauges.** The centroid is the area-weighted mean of the sampling cells' centres
(`frequency.areal.sampling_cells`, 0.05° cells with cosine-corrected area weights $`w_k`$):

```math
\bar\lambda = \sum_k w_k \lambda_k, \qquad \bar\phi = \sum_k w_k \phi_k. \qquad (1)
```

The stations whose `PRCP` inventory spans at least `min_years` years are ranked by WGS84 geodesic distance
from $`(\bar\lambda, \bar\phi)`$, ties by identifier (`records.ghcn.nearest_stations`). They are read in
that order, at most `search_limit` of them ($`3\times`$`count` by default), and a station is kept when it has
at least `min_years` complete years, until `count` are kept (20 by default, the statement of work's
number).

**Annual maxima.** `frequency.regional.annual_maxima_ndays`: the trailing $`D`$-day totals over complete
windows only, each window in the water year of its last day, a year used when at least 90 percent of its
days are valid, and its maximum the largest complete window.

**Fixed-interval correction.** Observer-day totals split storms, so the largest total of $`D`$ fixed days
understates the largest total over $`24D`$ consecutive hours. The maxima are multiplied by the NOAA
Atlas 14 factors (Perica et al., 2013, Table 4.5.1):

```math
x_{i,j} \leftarrow c_D\, x_{i,j}, \qquad c_1 = 1.12,\; c_2 = 1.04,\; c_3 = 1.03,\; c_4 = 1.02. \qquad (2)
```

Atlas 14 estimated each $`c_D`$ as the zero-intercept regression coefficient of concurrent unconstrained on
constrained annual maxima at hourly stations. A common factor leaves every L-moment ratio unchanged, so it
moves only the index flood. `fixed_interval_adjustment=False` turns it off.

**Regional analysis** (`frequency.regional.regional_screening`, Hosking and Wallis, 1997):

1. Sites without finite L-moment ratios are excluded; at least five sites are required.
2. The discordancy $`D_i`$ of each site (RMC.Numerics `RegionalData.Discordancy`) is compared with the
   critical value of Hosking and Wallis's Table 3.1; a discordant site is flagged, or dropped once with
   `discordant="drop"`.
3. The heterogeneity measures $`H_1, H_2, H_3`$ and the goodness-of-fit $`Z`$ of GLO, GEV, GNO, PE3 and GPA
   come from simulated regions drawn from the kappa distribution fitted to the regional ratios, with
   correlated sites through a Gaussian copula by default.
4. The growth curve $`q(F)`$ is the requested distribution fitted to the record-length-weighted regional
   ratios $`(1, t^R, t_3^R, t_4^R)`$ (RMC.Numerics `RegionalGrowthCurve`); GEV by default.
5. The areal index flood is the inverse-distance-squared weighted site L-means averaged over the cells:

```math
\mu = \sum_k w_k \frac{\sum_i d_{ik}^{-2}\, \ell_1^{(i)}}{\sum_i d_{ik}^{-2}}, \qquad (3)
```

   with $`d_{ik}`$ the geodesic distance from cell $`k`$ to gauge $`i`$. The watershed quantile is
   $`x(F) = \mu\, q(F)`$, multiplied by an areal reduction factor only when one is given.

6. **Bootstrap.** A parametric bootstrap of the whole regional analysis (1,000 realizations by default, the
   value in the statement of work's Table 9): each realization draws correlated site records of the observed
   lengths from the kappa parent, refits the growth curve, recomputes the index (3), and emits one GEV
   parameter row. The rows form the curve's `ParameterEnsemble`; the curve's mean curve, the mean of the
   realizations' CDFs, is the expected curve.

## Numerical implementation

Every statistic is RMC.Numerics (`RegionalData`, `RegionalHomogeneityTest`, `RegionalGrowthCurve`,
`MultivariateNormal`, `TimeSeries.MovingSum`); the facade adds only (1), (2), the search loop and the
records. Sums run in a fixed order, so a run is bitwise reproducible; the test
`test_the_facade_equals_the_step_by_step_library_calls_bitwise` holds the facade to the step-by-step
library calls.

## Parameters

| Parameter | Default | Range | Units |
|---|---|---|---|
| `duration_hours` | — | 24, 48, 72, 96 (6, 12 become 24) | h |
| `unit_system` | `"us"` | `"us"`, `"si"` | in or mm |
| `count` | 20 | at least 5 | gauges |
| `min_years` | 20 | at least 10 | years |
| `search_limit` | $`3\times`$`count` | at least `count` | stations |
| `distribution` | `"GEV"` | GLO, GEV, GNO, PE3, GPA, or None | — |
| `realizations` | 1,000 | at least 2 | — |
| `simulations` | 500 | at least 2 | — |
| `master_seed` | 12345 | integer | — |

## Assumptions and limitations

- The region is the nearest gauges, not a tested homogeneous region: a heterogeneous region (flag
  `heterogeneous-H1>2`) is reported, never refused, and its bootstrap understates the uncertainty.
- The inventory span filters candidates; completeness is judged on the record itself, so a station with a
  long but gappy record is read and then left out.
- The fixed-interval factors are Atlas 14 Volume 9's, estimated for the southeastern United States; other
  volumes publish similar factors.
- The bootstrap draws from the kappa parent, not the chosen distribution, and holds the site correlation
  fixed; the index's model error is not represented (see `regional_screening`).

## Validation

- `tests/frequency/test_ghcn_regional.py` replays a recorded GHCN-Daily fixture (21 stations near the
  Blakely Mountain Dam watershed, Arkansas; recorded by `scripts/record_ghcn_regional_fixture.py`, provenance
  and SHA-256 in `tests/frequency/fixtures/ghcn/blakely/provenance.json`) with no network: facade ≡ the
  library steps bitwise, the sub-daily rule, the fixed-interval factor's effect on the index only, the
  too-few-gauges refusal and the file round trip.
- The statistics are verified in `tests/frequency/test_regional_screening.py` and
  `tests/domain/grow/test_homogeneity.py` against RMC.Numerics.
- No external benchmark of the composed curve exists yet. On the Blakely fixture the 72-hour expected
  curve's depth at AEP 0.01 is 12.1 in, beside 12.5 in in the NOAA Atlas 14 3-day annual-maximum table at
  the point (34.57° N, 93.19° W) recorded in `tests/frequency/fixtures/atlas14/`: a descriptive comparison,
  not a gate.

## References

1. Hosking, J.R.M., and Wallis, J.R. (1997). *Regional Frequency Analysis: An Approach Based on
   L-Moments*. Cambridge University Press. doi:10.1017/CBO9780511529443.
2. Perica, S., et al. (2013). *NOAA Atlas 14 Volume 9 Version 2.0: Southeastern States*. NOAA National
   Weather Service, Silver Spring, Maryland. Section 4.5.2, Table 4.5.1.
3. Menne, M.J., Durre, I., Vose, R.S., Gleason, B.E., and Houston, T.G. (2012). An overview of the Global
   Historical Climatology Network-Daily database. *Journal of Atmospheric and Oceanic Technology* 29(7),
   897–910. doi:10.1175/JTECH-D-11-00103.1.
