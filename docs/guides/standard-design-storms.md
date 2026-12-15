# Standard design storms

A standard design storm is a published temporal distribution. It can be used as a rainfall pattern in place of, or
beside, historic AORC storms. `stochastics.frequency.design_storms.standard_storm` builds one at your model's time
step and hands it to the rainfall-frequency recipe as ordinary pattern templates. The method and its checks are in
the [technical reference](../technical-reference/standard-design-storms.md).

<!-- snippet: setup
from pathlib import Path
import stochastics
from stochastics.frequency.design_storms import fetch_temporal_distribution
ROOT = Path(stochastics.__file__).resolve().parents[2]
RECORDED = ROOT / "tests" / "frequency" / "fixtures" / "atlas14_temporal"
cache = "atlas14-temporal"
for name in ("orb_general_24h_temporal.csv", "orb_general_96h_temporal.csv"):
    region, area, hours = name.split("_")[:3]
    fetch_temporal_distribution(region, area, float(hours.rstrip("h")), cache_dir=cache,
                                transport=lambda url, path=RECORDED / name: path.read_bytes())
-->

## Which family to choose

| Family | When | Notes |
|---|---|---|
| NOAA Atlas 14 temporal distributions | Anywhere Atlas 14 covers | Pick the area from the HDSC temporal maps, then a quartile and a decile line. |
| NRCS Type I, IA, II, III | Legacy comparisons only | NEH 630.0403(8) concludes that their use be discontinued where Atlas 14 data exist. |

## An Atlas 14 storm

The Ohio River Basin general area has a 24-hour, second-quartile, median storm. The steps are hourly:

```python
from stochastics.frequency.design_storms import standard_storm

storm = standard_storm("atlas14", 24, 1.0, region="orb", area="general", quartile=2, decile=50,
                       cache_dir=cache)
print(storm.increments.size, round(float(storm.increments.sum()), 12))
print(storm.provenance["source"]["url"])
```

The first call fetches the file from the HDSC server and caches it. Later calls, and any call with
`offline=True`, read the cache. The quartile is the quarter of the duration that holds the largest share of the
depth: 1 is front-loaded and 4 is back-loaded. The decile line runs from 10 % (the most front-loaded) to 90 %.

For a 48- or 72-hour critical duration, ask for 48 or 72 hours. You get the 96-hour curve and a warning saying so,
because Atlas 14 publishes none at those durations. The recipe scales the curve's peak critical-duration window:

```python
long = standard_storm("atlas14", 72, 1.0, region="orb", area="general", quartile=1, cache_dir=cache,
                      offline=True)
print(long.curve.duration_hours, long.warnings[0][:60])
```

## Into the recipe

`to_pattern_templates` copies the unit-total increments to every sub-basin, because a design storm is spatially
uniform. Every month is eligible. The result is a `PatternTemplates` set, which feeds
`patterns_archive_from_templates` and the rainfall-frequency recipe like any other pattern set:

```python
templates = storm.to_pattern_templates(["Upper", "Lower"])
print(templates.templates[0].steps, templates.scaling_mode)
```

The pattern's step must be a supported pattern interval (1, 5, 15 or 30 minutes; 1, 6, 12 or 24 hours).

## NRCS types and storms longer than 24 hours

`standard_storm("nrcs", ...)` reads the packaged NRCS 24-hour tables at 0.1 hour. Every NRCS storm carries the
legacy caveat in `warnings`:

```python
storm = standard_storm("nrcs", 24, 0.5, nrcs_type="II")
print(storm.increments.size, float(storm.cumulative[24]), storm.warnings[0][:40])
```

Another table under the `stochastics.frequency.nrcs-distributions` 1.0 contract can be passed with
`nrcs_table=`.

For a storm longer than 24 hours, pass `ddf`. It can be the Atlas 14 point table with its `aep`, a mapping of
duration to depth, or `(durations, depths)`. The 24-hour core is then nested so that the depth in the window of
every duration from 24 hours up to the storm duration follows those depths. `nest_with_ddf` applies the same
construction to any core curve:

```python
from stochastics.frequency.design_storms import StandardCurve, nest_with_ddf

core = StandardCurve("example", "uniform 24-h core", 24.0, [0.0, 24.0], [0.0, 1.0])
nested = nest_with_ddf(core, 48.0, 1.0, {24.0: 5.0, 48.0: 6.0, 72.0: 6.6})
print(nested.duration_hours, nested.source["blocks_before_core"], nested.source["blocks_after_core"])
```
