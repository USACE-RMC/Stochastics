# SLAM transposition domains

`stochastics.domain` draws a transposition domain with **SLAM** (Spatial L-moments of Annual Maxima), the method of
SLAM-SIGSIM ported with its slam-plugin wrapper (see [SLAM transposition domains](../reference/domain.md) for the
stages, the corrected and SLAM-compatible behaviour, and the licence notices). A domain is the set of placements of
the watershed whose annual-maximum storms look like the watershed's own, judged by the L-moments of the composite
annual-maximum field under each placement against a bootstrap of the watershed's:

- **SIM** grows the domain on the sum of the four p-values to a multiple of the watershed's area (`values` are the
  multiples);
- **SIG** keeps the placements that pass all four Benjamini-Hochberg tests at a level, connected to the watershed
  (`values` are the levels).

The method needs the `domain` extra (`rasterio`, `shapely`, `pyproj`). [Growing a transposition domain
(GROW)](grow-domains.md) is the package's other domain method; the two share no statistics.

## A small synthetic run

`build_transposition_domains` reads one day at a time through a callable that returns the day's hourly
precipitation (`latitude` and `longitude` ascending, `rainrate` shaped `(24, rows, columns)` in mm per hour), as
`stochastics.exports.rainyday.read_rainyday_day` does for a RainyDay-format archive. Here the days are synthetic: the
first twelve days of six years on a 24 by 28 grid of 0.125 degree, wetter to the east.

```python
import numpy as np

from stochastics.domain import build_transposition_domains, read_watershed


class Day:
    """One day of hourly precipitation, as a RainyDay day file reads."""

    def __init__(self, rainrate):
        self.latitude = 34.0 + 0.125 * np.arange(24)
        self.longitude = -98.0 + 0.125 * np.arange(28)
        self.rainrate = rainrate


def read_day(day):
    rng = np.random.default_rng(int(day.astype("datetime64[D]").astype(int)))
    east = 4 + np.arange(28) * 12 // 27                          # a count ceiling growing to the east
    wet = rng.random((24, 24, 28)) < 0.2
    return Day((np.floor(rng.random((24, 24, 28)) * (east + 1)) * wet * 0.1).astype(np.float32))


days = [np.datetime64(f"{year}-01-01") + d for year in range(2001, 2007) for d in range(12)]
watershed = read_watershed({"type": "FeatureCollection", "features": [{
    "type": "Feature", "properties": {"name": "example"},
    "geometry": {"type": "Polygon", "coordinates": [[
        [-96.85, 35.95], [-96.55, 35.9], [-96.6, 35.55], [-96.3, 35.45], [-96.35, 35.2],
        [-96.95, 35.25], [-97.0, 35.6], [-96.85, 35.95]]]}}]})

run = build_transposition_domains(days, read_day, watershed, duration_hours=24, mode="SIG",
                                  values=[0.25, 0.05], trials=200, seed=20261022)
print(run.metadata["bootstrap"])
print([domain.significance_level for domain in run.significance.domains])
```

`trials=200` keeps the example quick; a study keeps the default 10,000 bootstrap trials. The seed is the job's
seed (the plugin passes its `seeds.json` entry): the draws come from the stream `TranspositionDomain:Bootstrap` of
it, recorded in `run.metadata`, so a rerun with the same seed draws the same domains.

## Writing the domain

`write_domain_geojson` writes the drawn domains as an RFC 7946 FeatureCollection in longitude and latitude, format
`stochastics.domain.transposition-domain` 1.0, with the run's metadata as a foreign member:

```python
import json

from stochastics.domain import write_domain_geojson

path = write_domain_geojson("transposition-domain.geojson", run.significance.domains, metadata=run.metadata)
document = json.loads(path.read_text(encoding="utf-8"))
print(document["format"], document["format_version"], len(document["features"]), "features")
```

## Choices

- `compatibility="corrected"` (the default) fixes SLAM's quirks (the first window, missing stamps, the SIG level
  order and the 8-bit cell counts); `"slam-compatible"` reproduces SLAM-SIGSIM exactly, with its fixed seed 42 and
  no `seed` argument.
- `composite="median"` tests the median composite field instead of the mean.
- `zero_cells` chooses a consistent rule for dry cells in the L-moments (SLAM's own rule keeps them at the anchors
  and drops them in the bootstrap).
- `season_start` and `season_end` (`MMDD`) restrict the annual maxima to a season.

The run holds every intermediate product (`annual_maxima`, `l_moments`, `bootstrap`, `p_values`, `similarity` and `significance`, the SIM and SIG
domains), so a report can show why a placement is in or out.
