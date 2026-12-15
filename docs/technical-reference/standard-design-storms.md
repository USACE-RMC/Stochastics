# Standard design storms

`stochastics.frequency.design_storms` turns published design-storm temporal distributions into rainfall patterns.
The output is an ordinary `PatternTemplates` set, which the rainfall-frequency recipe uses like any other pattern.
The module covers three families:

- the NOAA Atlas 14 temporal distributions;
- the NRCS Type I, IA, II and III 24-hour distributions, from the packaged 0.1-hour table;
- a nested extension of a 24-hour core storm beyond 24 hours.

## Notation

| Symbol | Meaning |
|---|---|
| $`T`$ | Storm duration, in hours |
| $`\Delta t`$ | Output time step, in hours |
| $`N = T / \Delta t`$ | Number of steps (it must be a whole number) |
| $`C(t)`$ | Cumulative fraction of the storm depth fallen by time $`t`$, with $`C(0) = 0`$ and $`C(T) = 1`$ |
| $`(t_k, c_k)`$ | The published knots of $`C`$ |
| $`P(d)`$ | Depth at duration $`d`$ from a depth-duration-frequency (DDF) table at one AEP |

## Mathematical formulation

### Resampling a cumulative curve

A curve is stored at its published knots. At step $`\Delta t`$ the cumulative fraction is interpolated linearly
between knots:

```math
C(i\,\Delta t) = c_k + \frac{i\,\Delta t - t_k}{t_{k+1} - t_k}\,(c_{k+1} - c_k), \qquad t_k \le i\,\Delta t \le t_{k+1}. \qquad (1)
```

Where a grid time coincides with a knot, the published value is returned exactly. The step increments are

```math
\delta_i = C(i\,\Delta t) - C((i - 1)\,\Delta t), \qquad i = 1, \dots, N. \qquad (2)
```

They are nonnegative and sum to $`C(T) - C(0) = 1`$. Linear interpolation of the cumulative mass conserves the
storm total and keeps the curve monotone.

### Scaling in the recipe

The recipe scales a pattern by the factor $`\lambda = D / M`$, where $`D`$ is the sampled depth and $`M`$ is the
pattern's largest critical-duration window depth (`compute_scale_factor`). The scaled pattern's peak window
therefore holds $`D`$, whatever the shape. A unit-total design storm needs no special scaling path. Its implied
total is $`D / M`$.

### DDF-nested extension of a 24-hour core

The core is the 24-hour curve with duration $`T_c = 24`$. The storm duration is $`T = T_c + n\,\Delta t`$. Write
$`d_k = T_c + k\,\Delta t`$ for $`k = 0, \dots, n`$. Depths $`P(d_k)`$ are interpolated linearly in $`\log P`$ against
$`\log d`$ through the supplied DDF points, and a supplied duration is read exactly. The ratios and flank increments
are

```math
r_k = \frac{P(d_k)}{P(T_c)}, \qquad e_k = r_k - r_{k-1}, \quad k = 1, \dots, n. \qquad (3)
```

The blocks are placed by alternating them around the core:

- $`e_1`$ goes immediately after the core;
- $`e_2`$ goes immediately before it;
- $`e_3`$ goes after $`e_1`$, and so on.

With $`b = \lfloor n/2 \rfloor`$ blocks before the core, the storm's step depths, in units of $`P(T_c)`$, are

```math
\bigl(e_{2b}, \dots, e_4, e_2,\; \delta^{\text{core}}_1, \dots, \delta^{\text{core}}_{24/\Delta t},\; e_1, e_3, \dots\bigr), \qquad (4)
```

and the cumulative fractions are their running sums divided by $`r_n`$. The window made of the core and its first
$`k`$ flank blocks is contiguous. It holds

```math
1 + \sum_{j=1}^{k} e_j = r_k, \qquad (5)
```

so the depth of every nested duration $`d_k`$ follows the supplied ratios. This is the alternating-block principle
of Chow, Maidment and Mays [3], applied around a whole 24-hour core instead of a single peak block. **The nesting
around an NRCS core is this library's construction, not an NRCS procedure.**

## Numerical implementation

- **Interpolation.** Interpolation runs through RMC.Numerics `Linear`: equation (1) uses no transform, and the
  DDF interpolation uses logarithmic $`x`$ and $`y`$.
- **Knots.** A grid time within $`10^{-9} T`$ of a knot takes the knot's value. The first grid value is set to exactly
  0 and the last to exactly 1.
- **Nesting.** If an interpolated flank increment exceeds the one before it (the DDF curve is locally convex in log
  space), `nonmonotone="raise"` refuses, naming the duration and the remedy. `"sort"` places the increments in
  descending order instead, and records that the nested windows then hold at least the supplied ratios. Real NOAA
  Atlas 14 depths beyond about 72 hours usually need `"sort"`: for 24, 48, 72 and 96-hour depths of 8.7, 10.1, 10.9
  and 11.6 in, the hourly increment ending at 73 h exceeds the one before it.
- **Atlas 14 files.**
  - The files come in two layouts, and the parser accepts either one for any area:
    - *Row tables*, as in the recorded Volume 1 and 2 files. Each has a `percent of duration` row of 13 points (25
      at 96 hours) and one row per decile.
    - *Column tables*, as in the recorded Volume 8 and 11 files. Time in hours runs down the first column, with one
      column per decile.
  - Both are read onto a uniform time axis $`t_k = kT/(K - 1)`$.
  - A printed axis value more than half a rounding unit off that grid is read as the grid value and recorded in
    `axis_corrections`. Example: the Volume 1 convective 24-hour first-quartile table prints 17.8 for 16.7 percent.
  - An interior value printed above 100 percent (rounding of the total, as in a line printed 100.04 then 100) is
    read as 100 and recorded in `monotone_repairs`, so the curve stays monotone once its last value is set to 100.
  - A decile line that drops by at most 0.1 percent is raised to the value before it and recorded in
    `monotone_repairs`. Example: the Texas area 2 96-hour third-quartile 80 % line prints 99.86 then 99.84. A larger
    drop is refused.
  - The fractions are the printed percentages divided by 100, with the last set to exactly 1.
- **Caching.**
  - Each Atlas 14 file is cached verbatim under contract `stochastics.frequency.atlas14-temporal-cache` 1.0. The
    cache holds one directory per request fingerprint, with `payload.csv` and a manifest holding its URL and
    SHA-256.
  - A cached file is checked against its digest before it is parsed.
  - `offline=True` never touches the network.
  - A transport failure raises `TemporalDistributionUnavailableError`, and a payload that does not parse is never
    cached.

## Parameters

| Parameter | Meaning | Values | Units |
|---|---|---|---|
| `family` | Storm family | `atlas14`, `nrcs` | — |
| `duration_hours` | Storm duration | Atlas 14: 6, 12, 24, 96; 48 and 72 return the 96-hour curve. NRCS: 24, or longer with `ddf` | h |
| `time_step_hours` | Output step; must divide the duration | for pattern templates: 1, 5, 15, 30 min; 1, 6, 12, 24 h | h |
| `region`, `area` | Atlas 14 temporal-distribution area (`ATLAS14_TEMPORAL_AREAS`) | for example `orb`/`general`, `mw`/`1` | — |
| `quartile` | Atlas 14 case | 1, 2, 3, 4, `all` | — |
| `decile` | Atlas 14 decile line | 10 to 90 (10 is the most front-loaded line) | % |
| `nrcs_type` | NRCS type | I, IA, II, III | — |
| `ddf`, `aep` | Depths by duration for the nested extension | a `PointDdfTable` with `aep`, a mapping, or `(durations, depths)` | any depth unit |
| `nonmonotone` | Rule for a rising flank increment | `raise`, `sort` | — |

The output fractions are dimensionless, so the same storm serves US customary and SI models.

## Assumptions and limitations

- **Atlas 14 distributions.**
  - The decile lines are pointwise percentiles of many observed accumulations. They are not storms that occurred
    [1].
  - The cases are fixed-length accumulations above a threshold, so the shapes lean front-loaded.
  - Appendix A.1 advises considering distributions that give higher peaks than the median when peak flow governs a
    design.
- **Case shares.** The share of cases in each quartile is published only in each volume's Appendix A.1 tables, not
  in the files. This module does not weight the quartiles; the caller picks one.
- **Choosing the area.** The temporal-distribution area is chosen by the caller from the HDSC maps. A point-in-area
  lookup from the HDSC shapefiles is not provided.
- **48- and 72-hour storms.** No Atlas 14 distribution is published at 48 or 72 hours. The 96-hour shape is used,
  and the recipe scales only its peak critical-duration window.
- **NRCS types.**
  - The types are legacy. NEH 630.0403(8) concludes that their use be discontinued in areas covered by NOAA Atlas 14
    data [2]. Every NRCS storm carries that caveat in `warnings`.
  - **Where the NRCS values come from.** The packaged table `stochastics/frequency/data/nrcs_24h_distributions.json`
    (contract `stochastics.frequency.nrcs-distributions` 1.0) holds the USDA NRCS Type I, IA, II and III 24-hour
    distributions at 0.1 h. Their source document is NEH Part 630 Chapter 4 and USDA NRCS WinTR-20. The numbers
    were read from the copy the HEC-HMS source file `ScsStorm.java` carries (commit 8df1bbe34); HEC-HMS is only the
    carrier of the values, not their source. Its arrays are cumulative fractions at a 1-minute step; every sixth
    value is kept, 241 per type. Only the numbers, public-domain USDA data, were taken; no HEC-HMS code was copied
    or paraphrased. The authoritative WinTR-20 tables could not be retrieved from NRCS: its WinTR-20
    software page returned "page not found", and NEH 630 Chapter 4 tabulates only the Type II ratios of its Figure
    4-31.
  - The table records the SHA-256 of the HEC-HMS source file and `data_sha256`, the SHA-256 of its `types` member
    as canonical JSON (sorted keys, no spaces), which `nrcs_type_curve` checks on every read. A caller may pass
    another table under the contract with `nrcs_table=`.
- **Spatial uniformity.** A standard storm is spatially uniform: every sub-basin receives the same series.
- **Nesting.** The nested extension assumes the supplied DDF depths share one AEP. The pattern's shape then belongs
  to that AEP, while the recipe samples magnitudes at every AEP.

## Validation

`tests/frequency/test_design_storms.py`, with zero HTTP, checks the following.

- **Recorded payloads.** Seven recorded HDSC files are pinned by SHA-256:
  - Ohio River Basin general at 6, 12, 24 and 96 hours;
  - Midwest area 1 at 24 hours;
  - Semiarid Southwest convective at 24 hours;
  - Texas area 2 at 96 hours.
- **Published ordinates.**
  - Spot ordinates of both layouts read exactly. For example, the Ohio River Basin 24-hour first-quartile 50 % line
    reads 0, 0.218, 0.435, … 1.
  - Every curve of every file is monotone from 0 to 1.
- **Resampling.**
  - At steps of 0.25, 0.5, 1 and 2 hours the resampled curve equals the published ordinate exactly wherever the grid
    meets a knot.
  - The increments are nonnegative and sum to 1 within $`10^{-14}`$.
- **Scaling.** After `compute_scale_factor`, the 6-hour peak window of the scaled storm equals the target depth to
  relative $`10^{-15}`$.
- **Nesting.**
  - On a power-law DDF ($`P = 3 d^{0.35}`$, which log-log interpolation reproduces exactly), every nested window of
    the extension holds $`P(d_k)/P(24)`$ to relative $`10^{-12}`$, at 30, 47, 72 and 96 hours.
  - The blocks alternate after, then before, the core.
  - At 24 hours the core itself is returned.
  - A convex DDF raises, and `"sort"` records its sorting.
- **Packaged NRCS table.**
  - Every type runs from exactly 0 to exactly 1, is monotone, and carries the pinned `data_sha256`.
  - The values at 8, 12 and 16 hours are pinned for every type (Type II: 0.120, 0.663, 0.880).
  - **The Type II table reproduces NEH 630 Chapter 4 Figure 4-31.** The largest window of each duration on the 0.1-h
    grid (30 minutes; 1, 2, 3, 6, 12 and 24 hours) equals the figure's ratio to within 0.0005, half of its printed
    third decimal (largest difference 0.0004, at 2 hours).
  - A tampered table and a missing file are refused. The contract checks also run on a synthetic table.

These methods are verified against the published tables and closed forms.

## References

1. G. M. Bonnin, D. Martin, B. Lin, T. Parzybok, M. Yekta and D. Riley, *NOAA Atlas 14, Precipitation-Frequency
   Atlas of the United States, Volume 2 Version 3.0*, Appendix A.1, "Temporal distributions of heavy
   precipitation". NOAA National Weather Service, 2004, revised 2006. The temporal-distribution files are on the
   HDSC page <https://hdsc.nws.noaa.gov/pfds/pfds_temporal.html>.
2. USDA Natural Resources Conservation Service, *National Engineering Handbook* Part 630 Hydrology, Chapter 4,
   "Storm Rainfall Depth and Distribution", 210-630-H, Amendment 88, August 2019, Section 630.0403.
3. V. T. Chow, D. R. Maidment and L. W. Mays, *Applied Hydrology*. New York: McGraw-Hill, 1988 (the alternating
   block method).
