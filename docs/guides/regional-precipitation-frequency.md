# Regional precipitation frequency from GHCN-Daily gauges

`stochastics.frequency.ghcn_regional.regional_curve` builds a screening-level precipitation-frequency
curve for a watershed from the daily rain gauges around it. Use it where NOAA Atlas 14 does not cover the
watershed, or as an independent check on an Atlas 14 curve. The method is the index-flood method with
L-moment regional frequency analysis (Hosking and Wallis, 1997). The rules and equations are in
[Regional precipitation frequency](../technical-reference/regional-precipitation-frequency.md).

## Build a curve

Give the watershed boundary (a CRS84 GeoJSON, or longitude/latitude rings), the critical duration and the
unit system. The function finds the 20 GHCN-Daily gauges nearest the watershed's centroid that have at
least 20 complete years. It fits the regional GEV growth curve, takes the areal index flood by
inverse-distance weighting, and estimates the expected curve by a 1,000-realization bootstrap.

<!-- snippet: setup
from pathlib import Path
import stochastics
ROOT = Path(stochastics.__file__).resolve().parents[2]
boundary = ROOT / "tests" / "frequency" / "assets" / "blakely-watershed-boundary.geojson"
ghcn_cache = ROOT / "tests" / "frequency" / "fixtures" / "ghcn" / "blakely"
-->

```python
from stochastics.frequency.ghcn_regional import regional_curve

result = regional_curve(boundary, duration_hours=72.0, unit_system="us",
                        cache_dir=ghcn_cache, offline=True)
print(len(result.gages), result.homogeneity["distribution"])
print(round(result.homogeneity["h1"], 2), result.homogeneity["discordant"])
```

Without `cache_dir` the station list, the inventory and each station's record are downloaded once into the
default cache (`<cache root>/ghcn`); `offline=True` reads only what is cached.

## What comes back

- `result.curve` is a `FrequencyCurve`, the same `stochastics.frequency.curve` record an Atlas 14 curve
  carries. Its mean curve is the expected curve.
- `result.gages` holds one row per gauge: identifier, name, position, distance, years used, L-moments,
  discordancy and weight in the index.
- `result.homogeneity` holds `H1`, `H2`, `H3`, the `Z` of each candidate distribution, the discordant
  gauges and the flags.
- `result.notices` holds plain-language notices, for example a sub-daily duration set to 24 hours.
- `result.record` is the provenance record: the search, the fixed-interval factor, the gauges, the
  homogeneity block, the expected curve and the full regional screening record.

```python
aeps = result.record["expected_curve"]["aeps"]
depths = result.record["expected_curve"]["depths"]
print(round(depths[aeps.index(0.01)], 2), result.record["fixed_interval"]["factor"])
paths = result.to_files("regional-curve")
print(sorted(paths))
```

## Durations

GHCN-Daily stations record one total per observer day, so the regional curve has daily durations only:
24, 48, 72 and 96 hours. A sub-daily critical duration (6 or 12 hours) becomes 24 hours, and a notice says
so:

```python
coerced = regional_curve(boundary, duration_hours=6.0, cache_dir=ghcn_cache, offline=True,
                         realizations=100, simulations=40)
print(coerced.record["duration_hours"], coerced.notices[0])
```

## When there are too few gauges

A regional analysis needs at least five gauges. If fewer qualify, the call fails and the message says
how to widen the search: a larger `search_limit`, a smaller `min_years` (not below 10), or another
curve source (NOAA Atlas 14 or a user-defined curve). If at least five but fewer than `count` qualify,
the curve uses those found and `notices` says so.

## Reading the homogeneity block

| Statistic | Reading |
|---|---|
| `H1 < 1` | Acceptably homogeneous |
| `1 <= H1 < 2` | Possibly heterogeneous (flag `possibly-heterogeneous-H1>1`) |
| `H1 >= 2` | Definitely heterogeneous (flag `heterogeneous-H1>2`): the bootstrap understates the uncertainty |
| `D_i` above the critical value | The gauge is discordant; it is flagged (or dropped with `discordant="drop"`) |
| `abs(Z) <= 1.64` | The candidate distribution fits the regional L-moment ratios |

The curve always uses the GEV growth curve, as the statement of work names it, unless you pass
`distribution=None` (the best-fitting candidate) or another candidate. A flag never stops the run.
