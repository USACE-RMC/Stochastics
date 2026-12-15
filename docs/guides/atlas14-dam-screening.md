# NOAA Atlas 14 for dam screening, and the partial-duration series

## Fixed settings for the dam screening tool

A dam screening tool (DST) request builds an Atlas 14 curve with no sampler settings exposed.
`stochastics.frequency.dst.dst_atlas14_curve` takes the boundary, the critical duration and the unit
system, and applies the fixed profile `DST_ATLAS14_PROFILE`:

| Setting | Value |
|---|---|
| Distribution and fit | GEV, method of percentiles over the basin-average Atlas 14 row |
| Effective record length | Solved against the published 90% interval at AEP 0.001, at least 50 years |
| Parameter sampler | The curve model's default: linked asymptotic normal, Latin hypercube draws |
| Realizations | 10,000 |
| Seed | 12345 |
| Interval | 90% (5% and 95% limits) |
| Output AEPs | The 39-node ladder from 0.99 to 1E-8 |

<!-- snippet: setup
from pathlib import Path
import stochastics
ROOT = Path(stochastics.__file__).resolve().parents[2]
boundary = ROOT / "tests" / "frequency" / "assets" / "blakely-watershed-boundary.geojson"
atlas14_cache = ROOT / "tests" / "frequency" / "fixtures" / "atlas14" / "blakely"
pds_payloads = ROOT / "tests" / "frequency" / "fixtures" / "atlas14"
-->

```python
from stochastics.frequency.dst import dst_atlas14_curve

curve = dst_atlas14_curve(boundary, duration_hours=72.0, unit_system="us",
                          cache_dir=atlas14_cache, offline=True)
profile = curve.record["dst_profile"]
print(profile["name"], profile["used"]["realizations"], profile["used"]["record_length_mode"])
print(profile["table9_comparison"]["realizations"])
```

The record's `dst_profile` section names the profile and its version, the settings requested, the settings
the estimate used and, for each setting of the statement of work's Table 9, the Table 9 value beside the
value used. Table 9 lists 1,000 realizations and an assumed 150-year record length; the profile keeps
10,000 realizations and the solved record length, and the comparison makes that visible in every record.
Callers that need other settings use `stochastics.frequency.atlas14_curve` directly.

## The partial-duration series

`fetch_point_table(..., series="pds")` reads the Atlas 14 partial-duration estimates. Atlas 14 publishes
them at average recurrence intervals (ARIs) of 1 to 1,000 years. The table's `aeps` are the annual
exceedance probabilities of those intervals by Langbein's formula, `AEP = 1 - exp(-1/ARI)`, and
`recurrence_intervals` keeps the published intervals.

```python
from stochastics.frequency.atlas14 import fetch_point_table, langbein_aep


def recorded(url):
    statistic = next(s for s in ("mean", "uppr", "lwr") if f"fe_text_{s}" in url)
    return (pds_payloads / f"blakely_point_pds_{statistic}.csv").read_bytes()


table = fetch_point_table(34.57, -93.19, series="pds", cache_dir="atlas14-cache", transport=recorded)
print(table.recurrence_intervals[:3], [round(a, 4) for a in table.aeps[:3]])
print(round(langbein_aep(100.0), 6))
```

When to use which series:

- **Annual maximum series (the default).** For frequency curves of annual maxima, the GEV screening fit,
  the expected curve and every stochastic run in this package.
- **Partial-duration series.** When a frequent event (an ARI below about 20 to 25 years, where the two
  series differ) should be read as the expected number of exceedances per year, as in drainage design.
  Atlas 14 computes its partial-duration estimates from the annual-maximum analysis at the Langbein AEPs,
  so after conversion they lie on the annual-maximum curve. The 1-year ARI adds a node at AEP 0.632, more
  frequent than the annual-maximum table's 0.5.

The two series have separate cache entries, and a payload of the other series is refused before it is
cached. The details are in
[Atlas 14 for dam screening](../technical-reference/atlas14-dam-screening.md).

## How precise is the expected curve?

The expected curve is a Monte Carlo average over parameter sets, so it carries Monte Carlo error. Each
`ExpectedCurveResult` reports it per output AEP: `exceedance_standard_errors` (on the probability scale),
`relative_exceedance_standard_errors` (divided by the AEP) and `depth_standard_errors` (in depth units).

```python
from pynumerics.distributions import GeneralizedExtremeValue
from stochastics.frequency.expected import expected_curve

result = expected_curve(GeneralizedExtremeValue(4.83, 1.24, -0.114), 115.5, 2000, 12345)
rare = result.output_aeps.index(1e-8)
print(round(result.mean_depths[rare], 1), round(result.depth_standard_errors[rare], 1))
```

At the default 10,000 realizations the mean depth at AEP 1E-8 carries about 3 percent Monte Carlo error;
use 50,000 realizations where the 1E-8 depth itself drives a decision.
