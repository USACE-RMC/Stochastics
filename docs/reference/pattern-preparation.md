# Storm-pattern preparation

`stochastics.pattern_preparation` turns raw storm patterns into prepared grids, so a pattern holder can
compute pattern summaries and materialize forcing that route bit-identically.

<!-- snippet: setup
import numpy as np
from stochastics.recipe import ForcingUnitTable, GridDeclaration
start_ticks = 630_822_816_000_000_000                                      # 2000-01-01
upper_depths = np.r_[np.zeros(40), np.full(48, 0.1), np.zeros(200)]        # 72 hours at 15 minutes
lower_depths = np.r_[np.zeros(10), np.linspace(0.1, 0.6, 12), np.zeros(50)]   # 72 hours at 1 hour
grid = GridDeclaration(time_step_hours=1.0, window_steps=72, critical_duration_hours=6.0)
units = ForcingUnitTable({"unit_id": ["u0", "u1"], "name": ["Upper", "Lower"], "kind": ["subbasin"] * 2,
                          "area": np.array([30.0, 10.0]), "area_fraction": np.array([0.75, 0.25]),
                          "geometry": [None] * 2, "crs": [None] * 2, "declared_order": [0, 1]})
-->

```python
from stochastics.pattern_preparation import DepthSeries, PatternEntry, prepare_storm_patterns

entry = PatternEntry("storm", series={"Upper": DepthSeries.regular(start_ticks, 0.25, upper_depths),
                                      "Lower": DepthSeries.regular(start_ticks, 1.0, lower_depths)})
prepared = prepare_storm_patterns([entry], [("Upper", 30.0), ("Lower", 10.0)], time_step_hours=1.0,
                                  window_steps=72, critical_duration_hours=6.0)
patterns = prepared.to_prepared(grid, units)          # stochastics.patterns.PreparedStormPatterns
```

- **Time frame.** Depths are period-ending, as in HEC-HMS: a depth stamped `s` is the increment over
  the source interval that ends at `s`, and grid index `k` is the routing step ending `k` steps after the start,
  the interval ((k − 1)Δt, kΔt]. Index 0 is the start instant: it carries no interval and is always dry, so a window
  of n steps holds n − 1 intervals and the critical duration may not exceed n − 1 steps.
- **Resampling.** Each source increment is spread uniformly over its interval (the spacing to the previous sample;
  the first interval repeats the following spacing; a single sample covers its declared interval, or one hour when
  the series is irregular) and prorated into every routing step it overlaps. Missing values, zeros and rain stamped
  at or before the start add nothing, so the depth inside the window's intervals is conserved. When the source
  step equals the routing step, each depth lands at the index of its own stamp.
- **Alignment.** All of an entry's sub-basins share one origin: the window start for window entries (the
  base-record samples at or after the start and at or before the end; the window covers the period after its start
  up to its end, so a sample stamped at the start is rain before the window), and for direct entries the start of
  the earliest first interval, so that interval lands at index 1.
- **Summary.** The basin average is summed in declared order from a zero accumulator with the area fractions
  (each area over the declared-order total); its peak critical-duration window over indices 1 to n − 1 and earliest
  start (at least 1) come from `stochastics.transposition.patterns.find_peak`. `to_prepared` checks that
  `PreparedStormPatterns`, which searches the same indices, reproduces both.
- **Coverage.** A window of n steps retains the span (origin, origin + (n − 1)Δt]; depth after it is dropped.
  `prepared.warnings` holds one warning per entry and sub-basin that loses depth, with the dropped and total
  depth: a direct entry of exactly n intervals on an n-step window loses its
  last.
- **Month pools.** Each month pools the eligible positive-weight entries with running sums of w/W, the last bound
  exactly one; `sample_index` returns the first entry whose bound exceeds the uniform.
- **Section 24 templates.** `patterns_archive_from_templates` prepares contract Section 24 templates on a declared
  grid and unit table and returns a `stochastics.patterns` 1.0 archive recording the templates as its source.

Dates are .NET ticks. Hydrograph patterns (linear interpolation of flow ordinates) are not covered yet.

::: stochastics.pattern_preparation
