# Precipitation frequency from a boundary

The national screening path turns a watershed boundary into a precipitation
frequency curve with full provenance: areal-averaged Atlas 14 quantiles with
their published 90 percent bounds, a GEV fitted to the full quantile set by the
method of percentiles, the Atlas 14 width-matching record length (the record
length whose GEV sampling uncertainty reproduces the published 1000-yr
confidence-interval width; not the catalog equivalent record length of a storm
catalog, which the package never computes), and the expected (posterior-predictive)
curve from the curve model's linked-normal parameter ensemble (Latin hypercube
draws, the same sampler as the record-length solve), tabulated exactly at every ladder node down
to AEP 1e-8, which the rainfall-frequency driver consumes (a smooth refit
summarizes it for reporting). The areal average of point depths is still a point
curve: the screening run applies the areal reduction factor to it.

<!-- snippet: skip downloads NOAA Atlas 14 grids for a study watershed -->
```python
from stochastics import frequency

# 1. Areal-average the Atlas 14 point tables over the staged boundary.
table = frequency.areal_average(
    "HEC-HMS Models/Blakely/gis/watershed-boundary.geojson",
    lambda lat, lon: frequency.fetch_point_table(lat, lon),
    cell_size_degrees=0.05,
)

# 2. Persist the table with its vintage and sampling provenance.
frequency.write_ddf_table("out/blakely", table,
                          boundary_source="gis/watershed-boundary.geojson")

# 3. Fit the 24-hour areally averaged point curve (method of percentiles, full set).
row = list(table.durations_hours).index(24.0)
fit = frequency.fit_gev(table.aeps, table.mean[row])

# 4. Solve the Atlas 14 width-matching record length from the published 1000-yr CI
#    width, or fall back to the documented assumed value when bounds are unavailable.
erl = frequency.solve_equivalent_record_length(
    fit, table.aeps, table.lower[row], table.upper[row])

# 5. The expected curve integrates natural variability and knowledge
#    uncertainty (the fat tail is the point) and refits into a smooth GEV.
expected = frequency.expected_curve(
    fit, erl["record_length"], allow_extrapolation_beyond_fit=True,
    fitted_minimum_aep=fit["minimum_aep"], fitted_maximum_aep=fit["maximum_aep"])
```

Everything is deterministic under the recorded seeds; the acquisition caches
verbatim server payloads under the `stochastics.frequency.atlas14-cache` 1.0
contract, and the table artifact follows `stochastics.frequency.ddf-table`
1.0 (see the contracts page, Sections 14 and 15). The bounds are averaged with
the same weights as the mean — a documented screening approximation. The
areal-reduction table and the critical-duration rule are in `arf_table` and
`duration`.

## From a boundary to an estimated curve

`atlas14_curve` runs the whole sequence in one call: it plans the 0.05-degree sampling
cells, reads each cell's Atlas 14 tables (from the cache when they are there), averages
them, detects the HUC-2 region, fits the chosen duration, solves the effective record
length against the published 90 percent width at AEP 0.001 (never below the Atlas 14
floor of 50 years; the Atlas 14 width-matching solve), and estimates the curve model,
`FrequencyCurve`. The record length solve
and the estimate share one sampling method and draw design, so the stored ensemble
reproduces the solved width. Progress arrives through a callback, and a cancel poll stops
the work between cells and between estimate blocks. Every step runs on the package's
kernels over RMC.Numerics.

<!-- snippet: skip downloads NOAA Atlas 14 grids for a study watershed -->
```python
from stochastics import frequency

def report(stage, completed, total):
    print(stage, completed, total)  # extracting_grids 12 153, averaging, fitting, ...

curve = frequency.atlas14_curve(
    "HEC-HMS Models/Blakely/gis/watershed-boundary.geojson",
    duration_hours=72.0, unit_system="us", name="Blakely 72-h Atlas 14",
    progress=report)

curve.record["erl"]["years"]          # the solved effective record length
curve.record["huc2"]["code"]          # "08", detected
curve.curve.results.mean_curve        # the curve model's mean curve

# Re-estimate only the confidence intervals at a specified record length; the
# table, the cells and the fit are reused.
rerun = frequency.rerun_with_record_length(curve, 80.0)

# Write the curve model (frequency-curve.json), the provenance record, the table and the
# view documents; from_files restores the estimated curve.
paths = rerun.to_files("out/blakely-72h")
same = frequency.Atlas14Curve.from_files("out/blakely-72h")
```

`fit_sibling_duration(curve, 48.0)` fits another duration of the same extraction
without fetching anything. The record (`atlas14-curve.json`) and the view documents a
viewer draws (the chart, the tabular results, the parameter sets, the cells and the
depth-duration-frequency view) are specified on the contracts page, Sections 19 and 20;
the HUC-2 layer's provenance is Section 21. The curve model is written as its
`stochastics.frequency.curve` 1.0 JSON record (`frequency-curve.json`); a directory
holding a `frequency-curve.xml` instead is refused.

## The kernels

The data plane above runs on the kernels: the fit, the width-matching solve, the expected curve
and the frequency-curve model, on the RMC.Numerics members they
call, bit for bit on one platform. They return result objects instead of dictionaries:

<!-- snippet: skip needs the Atlas 14 table of the first block -->
```python
import numpy as np

from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.expected import expected_curve
from stochastics.frequency.fit import fit_gev_to_quantiles
from stochastics.frequency.record_length import solve_equivalent_record_length

row = list(table.durations_hours).index(72.0)
fit = fit_gev_to_quantiles(table.aeps, table.mean[row])

# The Atlas 14 width-matching record length (plain simple-random draws, minimum 10 years).
solve = solve_equivalent_record_length(fit.distribution, table.aeps, table.lower[row], table.upper[row])

expected = expected_curve(fit.distribution, solve.record_length, allow_extrapolation_beyond_fit=True,
                          fitted_minimum_aep=fit.minimum_aep, fitted_maximum_aep=fit.maximum_aep)
simulation_input = expected.tabulated_curve      # exact at every ladder node

curve = FrequencyCurve.from_distribution(fit.distribution, "PrecipitationDepth", "USCustomary", 72.0, "Point")
curve.is_uncertain = True
curve.method, curve.draw_design = "AsymptoticNormal", "SimpleRandom"
curve.effective_record_length = solve.record_length
curve.estimate()
assert np.array_equal(curve.results.mean_curve, expected.mean_depths)   # the same ensemble mean
curve.to_json("out/blakely-72h-plain.json")                           # stochastics.frequency.curve 1.0
```

With the plain method and simple-random draws, the curve's mean equals the expected curve bit for
bit. A new `FrequencyCurve` defaults to the linked asymptotic normal with Latin-hypercube draws;
solve the record length with the same method and design
(`EquivalentRecordLengthOptions(method=..., draw_design=...)`) so that the stored ensemble
reproduces the solved width.

## Data source

NOAA Atlas 14, *Precipitation-Frequency Atlas of the United States*, Volumes 1-12 (Bonnin, G. M., et al., and
Perica, S., et al., 2004-2024), NOAA National Weather Service, Hydrometeorological Design Studies Center
(<https://www.weather.gov/owp/hdsc_currentpf>); the estimates are served by the Precipitation Frequency Data Server
(<https://hdsc.nws.noaa.gov/hdsc/pfds/index.html>). Cite the volume and version a study's points fall in; the cache
manifest records them per point.
