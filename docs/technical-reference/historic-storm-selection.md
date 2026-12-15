# Historic storm selection

`stochastics.transposition.storm_selection` picks a few historic storms to route, five by default for dam
screening. A storm qualifies when it is significant against the storm record's own climatology, and the chosen
storms are spread across storm length, position over the basin and season. Each chosen storm carries the numbers
that justify it.

## Notation

| Symbol | Meaning |
|---|---|
| $`D_c`$ | Critical duration, in hours |
| $`x_j`$ | Basin-average depth of storm $`j`$ in its peak $`D_c`$ window |
| $`m_{(1)} \le \dots \le m_{(n)}`$ | The record's $`n`$ annual maxima of basin-average $`D_c`$ depth, sorted |
| $`T`$ | Significance return period (10 years by default) |
| $`q_T`$ | Significance depth, the quantile of nonexceedance $`1 - 1/T`$ |
| $`w_j`$, $`\mathbf{c}_j`$, $`\mu_j`$ | Storm $`j`$'s wet-period length, centroid offset and month |

## Mathematical formulation

### Significance

Storm $`j`$ is significant when $`x_j \gt q_T`$. The significance ratio $`x_j / q_T`$ is reported for every storm.

**Empirical estimate** (the default). The $`i`$-th smallest annual maximum sits at its Weibull plotting position
$`p_i = i / (n + 1)`$, and $`q_T`$ is interpolated linearly in $`p`$ between the bracketing order statistics:

```math
q_T = m_{(i)} + \frac{(1 - 1/T) - p_i}{p_{i+1} - p_i}\,\bigl(m_{(i+1)} - m_{(i)}\bigr), \qquad p_i \le 1 - 1/T \le p_{i+1}. \qquad (1)
```

This is the Hyndman–Fan type 6 sample quantile [2], computed by RMC.Numerics `Statistics.Percentile`. The Weibull
position is the expected nonexceedance probability of the $`i`$-th order statistic for any parent distribution [3].
The estimate assumes no distribution, and it lies inside the sample when $`n \ge T - 1`$. A shorter record holds
$`q_T`$ at $`m_{(n)}`$ and records a note.

**GEV by L-moments** (`method="gev_lmoments"`). A GEV is fitted to the annual maxima by L-moments [1] (RMC.Numerics
`GeneralizedExtremeValue.Estimate`), and $`q_T = F^{-1}(1 - 1/T)`$. It is smoother for short records, but it depends
on the fitted shape. It needs every annual maximum to be positive.

**Why the record's own climatology.** NOAA Atlas 14 is not used. It does not cover every basin, and the record's
own annual maxima judge the storms on the same data and the same basin-average measure as the storms themselves.

### Diversity

Among the significant storms, the distances between storms $`a`$ and $`b`$ are each normalized to $`[0, 1]`$:

```math
\begin{aligned}
d_{\text{dur}} &= \frac{\lvert \ln(w_a / w_b) \rvert}{\max_{i,j} \lvert \ln(w_i / w_j) \rvert},
\\ d_{\text{cen}} &= \frac{\lVert \mathbf{c}_a - \mathbf{c}_b \rVert}{\max_{i,j} \lVert \mathbf{c}_i - \mathbf{c}_j \rVert},
\\ d_{\text{sea}} &= \frac{\min(\lvert \mu_a - \mu_b \rvert,\; 12 - \lvert \mu_a - \mu_b \rvert)}{6}.
\end{aligned} \qquad (2)
```

The maxima run over the significant storms. A component whose maximum is zero is zero. The combined distance is
the weighted mean

```math
d(a, b) = \frac{\omega_{\text{dur}} d_{\text{dur}} + \omega_{\text{cen}} d_{\text{cen}} + \omega_{\text{sea}} d_{\text{sea}}}
{\omega_{\text{dur}} + \omega_{\text{cen}} + \omega_{\text{sea}}}, \qquad (3)
```

with equal weights by default. The selection is greedy max-min, the farthest-point rule of Gonzalez [4]:

1. The deepest significant storm is chosen first.
2. Each next storm maximizes $`\min_{s \in S} d(j, s)`$ over the storms $`S`$ already chosen. Its diversity score is
   that minimum, and the three components of its nearest chosen storm are reported.
3. Ties go to the deeper storm, then to the smaller storm identifier, so the result is deterministic.
4. If fewer storms are significant than requested, the remaining places go to the deepest other storms. They are
   flagged as not significant, and a warning is added.

### Catalog storm attributes

`select_historic_storms` reads a storm catalog through prepared `ResponseKernels`. **Only storms that fell over
the basin are used: every storm is read at its native location, never transposed.** A storm whose footprint does
not cover the watershed at its native location is skipped.

- **Candidates.** Each storm over the basin is read at the native placement, as `rank_historic_storms` reads it
  with `placement="native"`:
  - $`x_j`$ is `find_peak` of its basin-average hyetograph at $`D_c`$.
  - $`w_j`$ is the span of whole steps holding the central 90 % of that hyetograph's depth, from the 5 % point to the
    95 % point.
  - $`\mathbf{c}_j`$ is the depth-weighted centroid of the storm's time-collapsed field minus the watershed's
    area-weighted centroid, both on the catalog grid. It is divided by the watershed's equivalent radius
    $`\sqrt{A/\pi}`$, with east and north positive.
  - $`\mu_j`$ is the storm date's month.
- **Climatology.** The annual maxima are the same at-site depths, so the significance test is like for like:
  - Each storm contributes its $`D_c`$ depth to its calendar year.
  - The record holds $`\mathrm{round}(\text{record years})`$ years.
  - Years with no storm enter as zero. With the empirical estimate they change $`q_T`$ only if they reach the top
    tenth of the record.
- **Fixed-basin AORC scans.** For a fixed-basin AORC scan, `basin_scan_annual_maxima` gives the eligible years'
  annual basin maxima at a scanned duration, for `significance_threshold`.

## Numerical implementation

- **Statistics.** The empirical quantile and the GEV fit run in RMC.Numerics; the module adds no statistics of its
  own.
- **Cost.** The candidate loop reads each storm once: its kernels' basin-average hyetograph and collapsed field.
- **Selection order.** The greedy loop is $`O(k^2 m)`$ for $`k`$ chosen storms among $`m`$ significant ones.
- **Record-length warning.** A record shorter than `minimum_record_years` (20 by default) adds a warning, because a
  short record's 10-year depth is poorly determined.

## Parameters

| Parameter | Meaning | Default | Units |
|---|---|---|---|
| `critical_duration_hours` | $`D_c`$ | — | h |
| `count` | Storms to choose | 5 | — |
| `return_period` | $`T`$ | 10 | years |
| `method` | `empirical` or `gev_lmoments` | `empirical` | — |
| `weights` | $`\omega_{\text{dur}}, \omega_{\text{cen}}, \omega_{\text{sea}}`$ | 1, 1, 1 | — |
| `minimum_record_years` | Short-record warning threshold | 20 | years |
| `mass_fraction` | Central depth share defining the wet period | 0.9 | — |

Depths are in the catalog's depth units, and the results are unit-free ratios.

## Assumptions and limitations

- **Native storms only.** Candidates and climatology are both the storms that fell over the basin, at their native
  location. A large storm that missed the basin is never offered, even if it would have been severe there. A
  basin that few catalog storms crossed can therefore have fewer than five significant storms; the rest are filled
  by depth rank and flagged.
- **Missing years.** The catalog holds only its own storms. A year whose largest basin-average storm is not in the
  catalog enters as zero. That is harmless for the empirical upper quantile, but a GEV fit refuses it.
- **Normalizing the distances.** The diversity components are normalized by the significant storms' own spread, so
  the scores compare storms within one selection, not across basins.
- **Wet period.** The wet-period length is a library definition (the central 90 % of the depth), not a published
  storm-duration standard.

## Validation

`tests/transposition/test_storm_selection.py` checks the following.

- **Significance depth.**
  - The empirical quantile sits exactly on an order statistic ($`n = 19`$, $`p = 0.9`$) and halfway between two
    ($`n = 24`$).
  - Records shorter than $`T - 1`$ years hold the largest maximum.
  - The GEV quantile equals the Hosking closed form $`\xi + \alpha(1 - (-\ln p)^{\kappa})/\kappa`$ at the fitted
    parameters.
- **Selection.**
  - The first pick and its ties are deterministic.
  - The greedy order and scores match a hand computation.
  - Changing the weights changes the choice.
  - Fill storms are flagged, and the warnings fire.
- **Catalog candidates.** On a synthetic catalog, the depth, wet period, centroid offset and month equal hand-worked
  values at the native placement, and a storm whose footprint misses the watershed is skipped.
- **Catalog annual maxima.** They zero-fill missing years, and the end-to-end selection agrees with the
  hand-computed threshold.

## References

1. J. R. M. Hosking, "L-moments: analysis and estimation of distributions using linear combinations of order
   statistics," *Journal of the Royal Statistical Society, Series B*, vol. 52, no. 1, pp. 105–124, 1990,
   doi:10.1111/j.2517-6161.1990.tb01775.x.
2. R. J. Hyndman and Y. Fan, "Sample quantiles in statistical packages," *The American Statistician*, vol. 50,
   no. 4, pp. 361–365, 1996, doi:10.1080/00031305.1996.10473566.
3. L. Makkonen, "Plotting positions in extreme value analysis," *Journal of Applied Meteorology and Climatology*,
   vol. 45, no. 2, pp. 334–340, 2006, doi:10.1175/JAM2349.1.
4. T. F. Gonzalez, "Clustering to minimize the maximum intercluster distance," *Theoretical Computer Science*,
   vol. 38, pp. 293–306, 1985, doi:10.1016/0304-3975(85)90224-5.
