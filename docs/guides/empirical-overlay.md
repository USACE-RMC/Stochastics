# Observed annual maxima over a simulated curve

A simulated flow- or stage-frequency curve is usually read beside the gauge's own record.
`stochastics.postprocess.overlay.empirical_overlay` takes a daily record and returns the observed annual maxima of
its `days`-day means with their plotting positions, the points to draw over the curve. It is a comparison: it never
enters the simulated curve
([contract Section 55](../contracts.md#55-empirical-annual-maximum-overlay-stochasticspostprocessempirical-overlay-10)).

The record is a `stochastics.records.RecordSeries` on a daily step, for example `records.read_nwis_daily` for a USGS
discharge or gage-height record. A small one is built here:

```python
import numpy as np

from stochastics.postprocess.overlay import empirical_overlay
from stochastics.records.series import RecordSeries, datetime64_to_ticks

days = np.arange(np.datetime64("2000-10-01"), np.datetime64("2004-10-01"), dtype="datetime64[D]")
flow = np.full(days.size, 120.0)
for date, peak in {"2001-02-10": 4100.0, "2002-06-01": 2600.0, "2003-01-05": 9000.0, "2004-03-12": 5200.0}.items():
    flow[days == np.datetime64(date)] = peak
record = RecordSeries(datetime64_to_ticks(days.astype("datetime64[s]")), 24.0, {"discharge": flow},
                      {"discharge": "cfs"}, record_id="USGS 01234567")
overlay = empirical_overlay(record, days=1, plotting_position="rfa-median")
print(overlay.years.tolist(), overlay.values.tolist())
print([round(a, 4) for a in overlay.aeps.tolist()])
```

```text
[2001, 2002, 2003, 2004] [4100.0, 2600.0, 9000.0, 5200.0]
[0.6136, 0.8409, 0.1591, 0.3864]
```

Rank `i` of `n` by descending value has AEP `(i - a) / (n + 1 - 2a)`, where `a` depends on the plotting position:

| `plotting_position` | `a` |
|---|---|
| `weibull` (the default) | 0 |
| `rfa-median` (RMC-RFA's median) | 0.3 |
| `gringorten` | 0.44 |
| `hazen` | 0.5 |

Windows and years:

- `days` above 1 takes trailing `days`-day means, each dated by the last day of its window. A window across a missing
  day is not complete and is not used.
- A year is used when 90 % of its days are valid (`min_complete_fraction`).
- Years are water years by default (`year="calendar"` for calendar years). `skipped_years` lists the rest.

`write_empirical_overlay(stem, overlay)` writes `stem.overlay.parquet` and its CSV twin, and `read_empirical_overlay`
reads them back.
