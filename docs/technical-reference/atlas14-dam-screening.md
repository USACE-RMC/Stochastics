# Atlas 14 for dam screening: the fixed profile, the partial-duration series and the expected curve's error

This page covers three additions to the Atlas 14 path: the dam screening tool's fixed profile
(`frequency.dst`), the partial-duration series (`frequency.atlas14`), and the Monte Carlo standard
error of the expected curve (`frequency.expected`). The usage guide is
[NOAA Atlas 14 for dam screening](../guides/atlas14-dam-screening.md).

## The fixed profile

### Mathematical formulation

`dst_atlas14_curve` is `atlas14_curve` with every sampler argument fixed by `DST_ATLAS14_PROFILE`: the GEV
fitted by the method of percentiles to the basin-average row; the record length $`n`$ solved so that the
5–95% width of the sampled quantile at AEP 0.001 equals Atlas 14's published 90% width (at least 50
years); the curve model's default sampler (linked asymptotic normal parameters drawn by Latin hypercube);
$`R = 10{,}000`$ realizations; seed 12345; a 90% interval; the 39-node output ladder from 0.99 to $`10^{-8}`$.

### Statement of work comparison

| Table 9 setting | Table 9 | Used |
|---|---|---|
| Distribution | GEV | GEV |
| Realizations | 1,000 | 10,000 |
| Effective record length | 150 years | solved (at least 50 years) |
| Output increments, AEP range | 100, 0.9 to 1E-8 | 39, 0.99 to 1E-8 |
| Lower and upper limits | 5 and 95 | 5 and 95 |
| Seed | 12345 | 12345 |

Every record carries this table in `dst_profile.table9_comparison`. The departures keep the package's methods,
which give a finer estimate of the rare tail than the statement of work's bootstrap settings.

### Validation

`tests/frequency/test_dst.py`: on the recorded Blakely Atlas 14 fixtures the profile's curve equals
`atlas14_curve` at its defaults bit for bit, and its record differs only by the `dst_profile` section.

## The partial-duration series

### Mathematical formulation

Atlas 14's partial-duration (PDS) payloads head their columns with average recurrence intervals $`T`$ in
years. Langbein's (1949) relation gives the annual exceedance probability of an event whose exceedances
arrive as a Poisson process of rate $`1/T`$ per year:

```math
\mathrm{AEP} = 1 - e^{-1/T}. \qquad (1)
```

Atlas 14 computes its PDS estimates by evaluating its annual-maximum analysis at the AEPs of (1)
(Perica et al., 2013, section 4.6.4), so the converted PDS points lie on the annual-maximum curve.

### Numerical implementation

`langbein_aep` evaluates (1) as $`-\mathop{\mathrm{expm1}}(-1/T)`$, exact to the last bits for large $`T`$. The
parser recognizes the header `by duration for ARI (years):`, keeps the intervals in
`PointDdfTable.recurrence_intervals` and the AEPs in `PointDdfTable.aeps`. The series is part of the cache
fingerprint, and a payload whose `Time series type` is not the requested series is refused before it is
cached.

### Assumptions and limitations

- The GEV screening fit, the record-length solve and the expected curve read the annual maximum series;
  `atlas14_curve` builds from it.
- An ARI below about 20 to 25 years is where the two series differ; at long intervals (1) gives
  $`\mathrm{AEP} \approx 1/T`$.

### Validation

`tests/frequency/test_atlas14.py` replays recorded PDS payloads at the Blakely point: the intervals and
the depths verbatim, the AEPs equal to (1) at $`10^{-15}`$, every converted PDS depth within 2% of the
annual-maximum table interpolated in log AEP at 6 hours, 24 hours and 3 days (the tables round to three
figures), separate cache entries with offline replay, and the refusal of the other series.

## Monte Carlo standard error of the expected curve

### Mathematical formulation

The expected curve's exceedance probability at depth $`x`$ is the mean of the $`R`$ valid members'
exceedance probabilities $`G_r(x) = 1 - F_r(x)`$:

```math
\bar G(x) = \frac{1}{R}\sum_{r=1}^{R} G_r(x). \qquad (2)
```

With independent members its Monte Carlo standard error is

```math
\mathrm{se}_G(x) = \frac{s_G(x)}{\sqrt{R}}, \qquad s_G^2(x) = \frac{1}{R-1}\sum_{r=1}^{R}\bigl(G_r(x) - \bar G(x)\bigr)^2, \qquad (3)
```

and the delta method through $`\bar F = 1 - \bar G`$, whose slope is the mean density $`\bar g(x) = \frac{1}{R}\sum_r g_r(x)`$, gives the depth's standard error at a fixed AEP:

```math
\mathrm{se}_x = \frac{\mathrm{se}_G(x)}{\bar g(x)}. \qquad (4)
```

`ExpectedCurveResult.exceedance_standard_errors` holds (3) and `depth_standard_errors` holds (4), both
evaluated at each output AEP's mean depth; `relative_exceedance_standard_errors` divides (3) by the AEP.
They are new fields: every existing value is unchanged.

### Numerical implementation

Each valid parameter row is set on one clone of the parent; `CCDF` and `PDF` are evaluated at all output
depths in one array call each; the column standard deviations (divisor $`R - 1`$) and column means are
RMC.Numerics `Statistics.ColumnStandardDeviations` and `Statistics.ColumnMeans`: `se_G[j] = Statistics.StandardDeviation(G[:, j]) / Math.Sqrt(R)` and
`se_x[j] = se_G[j] / Statistics.Mean(g[:, j])`, with `G[r, j] = member_r.CCDF(x_j)`,
`g[r, j] = member_r.PDF(x_j)`, over the valid rows in sampling order.

### Why the sample standard deviation over the square root of R

`expected_curve` draws its rows by plain simple random sampling, so the members are independent and (3) is
the standard error of the mean (2). Batch means would estimate the same quantity with fewer degrees of
freedom and are needed only for correlated draws. For Latin hypercube rows (the curve model's default
design) (3) is conservative: the Latin hypercube variance of a mean is no larger than the simple random one
for outputs monotone in each input (McKay et al., 1979) and asymptotically never larger (Stein, 1987).

### Magnitudes

For the Blakely-like GEV ($`\xi = 4.8294`$, $`\alpha = 1.2409`$, $`\kappa = -0.1136`$, $`n = 115.5`$ years) at
seed 12345:

| Realizations | AEP $`10^{-4}`$: $`\mathrm{se}_G/\mathrm{AEP}`$, $`\mathrm{se}_x/x`$ | AEP $`10^{-8}`$: $`\mathrm{se}_G/\mathrm{AEP}`$, $`\mathrm{se}_x/x`$ |
|---|---|---|
| 1,000 | 6.0%, 1.2% | 19.8%, 5.1% |
| 10,000 | 2.0%, 0.41% | 11.6%, 3.3% |
| 50,000 | 0.88%, 0.18% | 4.2%, 1.2% |

The members' exceedance probabilities at $`10^{-8}`$ are heavy-tailed, so the standard error estimated
there is itself noisy and falls faster than $`1/\sqrt{R}`$ between these counts. At the default 10,000
realizations the mean depth at $`10^{-8}`$ carries about 3% Monte Carlo error and the depth at $`10^{-4}`$ well
under 1%.

### Validation

`tests/frequency/test_expected.py`: (3) and (4) equal an independent member-by-member computation with
fresh distributions and NumPy moments at $`10^{-12}`$ relative; existing values are bitwise unchanged; the
error falls as $`1/\sqrt{R}`$ (a 16-fold count gives a ratio within 3.4 to 4.6); round trip and length checks.

## References

1. Langbein, W.B. (1949). Annual floods and the partial-duration flood series. *Transactions, American
   Geophysical Union* 30(6), 879–881. doi:10.1029/TR030i006p00879.
2. Perica, S., et al. (2013). *NOAA Atlas 14 Volume 9 Version 2.0: Southeastern States*. NOAA National
   Weather Service, Silver Spring, Maryland. Section 4.6.4.
3. McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A comparison of three methods for selecting
   values of input variables in the analysis of output from a computer code. *Technometrics* 21(2),
   239–245. doi:10.1080/00401706.1979.10489755.
4. Stein, M. (1987). Large sample properties of simulations using Latin hypercube sampling.
   *Technometrics* 29(2), 143–151. doi:10.1080/00401706.1987.10488205.
