# Choosing historic storms automatically

Five historic storms are routed in a dam screening run. Picking the five deepest tends to give five near-copies.
`stochastics.transposition.storm_selection` chooses them in two steps:

1. It keeps the storms whose basin-average depth at the critical duration beats the record's own 10-year depth.
2. Among those, it picks the ones that differ most in length, position over the basin and season.

Every pick comes with its reason and scores. The method is in the
[technical reference](../technical-reference/historic-storm-selection.md).

## From a storm catalog

Only storms that fell over the basin are used: each storm is read at its native location, never transposed. With
prepared transposition kernels over your catalog and watershed:

<!-- snippet: skip needs a storm catalog and watershed kernels -->
```python
from stochastics.transposition.storm_selection import select_historic_storms

result = select_historic_storms(kernels, critical_duration_hours=72.0)
for storm in result.selected:
    print(storm.order, storm.candidate.label, round(storm.significance_ratio, 2), storm.reason)
print(result.warnings)
```

Each storm's `placement_index` is its native placement; extract its pattern there with `extract_historic_patterns`
and `placement="native"`.
`result.to_dict()` gives a JSON-ready record of everything the screening tool shows:

- the threshold depth and how it was estimated;
- the record length;
- each storm's significance ratio and diversity scores;
- the warnings.

## The two steps on their own

`significance_threshold` takes any annual-maximum series, for example a fixed-basin AORC scan's (through
`basin_scan_annual_maxima`). `select_diverse_storms` takes any candidates you describe:

```python
from stochastics.transposition.storm_selection import StormCandidate, select_diverse_storms, significance_threshold

annual_maxima = [52.0, 61.0, 48.0, 75.0, 66.0, 58.0, 90.0, 55.0, 71.0, 63.0, 59.0, 80.0,
                 47.0, 68.0, 53.0, 77.0, 62.0, 57.0, 85.0, 50.0, 64.0, 70.0]
threshold = significance_threshold(annual_maxima)          # the 10-year depth, Weibull positions
storms = [StormCandidate(0, 120.0, 30.0, (0.0, 0.2), 9, label="hurricane remnant"),
          StormCandidate(1, 110.0, 28.0, (0.1, 0.1), 9, label="tropical storm"),
          StormCandidate(2, 95.0, 70.0, (-1.5, 0.4), 3, label="spring frontal"),
          StormCandidate(3, 92.0, 8.0, (0.8, -1.0), 7, label="summer convective"),
          StormCandidate(4, 40.0, 24.0, (0.0, 0.0), 5, label="minor")]
result = select_diverse_storms(storms, threshold, count=3)
print(round(threshold.depth, 3))
for storm in result.selected:
    print(storm.order, storm.candidate.label, storm.reason)
```

The tropical storm is almost a copy of the hurricane remnant, so the spring frontal and summer convective storms are
chosen ahead of it.

## Settings

- `return_period` defaults to 10 years.
- `method="gev_lmoments"` fits a GEV by L-moments instead of reading the plotting positions.
- `weights` changes the balance of duration, centroid and season.
- `minimum_record_years`, 20 by default, sets the record length below which a warning is raised.
- When fewer storms are significant than requested, the rest are filled by depth rank. They are marked as not
  significant and explained in `warnings`.
