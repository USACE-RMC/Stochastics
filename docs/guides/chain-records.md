# Records for date-index chains

The date-index chain sampler resamples a record by emitting indices into it. This guide builds the
records: AORC for any basin by default, and gauge records added beside it so that one shared chain
gathers every site and variable coherently. The API is in the [record readers reference](../reference/records.md).

## An offline example

A chain needs only a record's calendar, its validity and, for kNN, its features. Three synthetic years of daily
rain and temperature with a ten-day gap, resampled by a kNN chain within 15 days of each target date, then by a
stationary bootstrap at the automatic block length:

```python
import numpy as np
from stochastics.chains import (ChainRecord, DateIndexChainSampler, SeasonWindow, chain_generator, gather,
                                optimal_block_length)
from stochastics.records import datetime64_to_ticks

rng = np.random.default_rng(7)
days = np.arange("2000-01-01", "2003-01-01", dtype="datetime64[D]")          # 1,096 days, one leap year
ticks = datetime64_to_ticks(days.astype("datetime64[s]"))
day = np.arange(days.size) % 365
u = rng.random((3, days.size))
rain = -4.0 * np.log1p(-u[0]) * (u[1] < 0.35)                             # zero-inflated daily rain, mm
temperature = 15.0 - 10.0 * np.cos(2 * np.pi * day / 365) + 4.0 * (u[2] - 0.5)
valid = np.ones(days.size, dtype=bool)
valid[400:410] = False                                                      # a ten-day gap

record = ChainRecord(ticks, 24.0, valid=valid, features=np.column_stack([rain, temperature]))
sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15))
chain = sampler.knn(int(ticks[0]), 365, chain_generator(12345, "met"))
values = gather(chain, {"rain": rain, "temperature": temperature})
print(chain.indices[:8].tolist(), chain.draws_used)
print(round(float(values["rain"].sum()), 3), round(float(values["temperature"].mean()), 3))

selection = optimal_block_length(rain)
print(round(selection.stationary, 4), round(selection.circular, 4), selection.bandwidth)
blocks = sampler.stationary(int(ticks[0]), 365, max(1.0, selection.stationary), chain_generator(12345, "blocks"))
print(blocks.indices[:8].tolist(), int(blocks.restarts.sum()), blocks.draws_used)
```

```text
[1082, 729, 14, 12, 10, 385, 5, 8] 365
441.022 15.303
1.7122 1.9599 2
[377, 13, 14, 15, 16, 10, 11, 734] 208 729
```

The kNN chain takes one draw per step (365) and the stationary chain `1 + 2 (L − 1)` (729); its 208 restarts at
a mean block length of 1.7 days include the forced restarts at the gap and the record end. The automatic block
length is reported, never applied: the code passes it on, raised to at least one step.

A record read from a CSV file carries its own units and validity. The `NA` cell is a gap; the antecedent
two-day total is valid only where both earlier days are; two-day blocks align on whole multiples of 48 hours
counted from 0001-01-01, so the partial blocks at either end are dropped, and a block holding the gap is invalid
for rain but not for temperature:

```python
import tempfile
from pathlib import Path

from stochastics.chains import DateIndexChainSampler, SeasonWindow, chain_generator
from stochastics.records import read_csv_record

rain = [0.0, 5.2, 12.7, "NA", 0.0, 3.1, 0.4, 8.8, 0.0, 1.5]
temperature = [10.5, 11.0, 9.75, 8.0, 7.5, 9.0, 12.25, 13.0, 11.5, 10.0]
dates = [f"2000-02-{day}" for day in range(22, 30)] + ["2000-03-01", "2000-03-02"]
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "met.csv"
    rows = [f"{d},{r},{t}" for d, r, t in zip(dates, rain, temperature)]
    path.write_text("\n".join(["date,rain,temperature", *rows]) + "\n", encoding="utf-8")
    met = read_csv_record(path, step_hours=24.0, units={"rain": "mm", "temperature": "degC"},
                          time_basis="local", record_id="met")
met = met.with_antecedent_total("rain", 2)
two_day = met.select(["rain", "temperature"]).aggregate(48.0)
print(met.length, met.valid["rain"].astype(int).tolist())
print(met["rain_antecedent_2"].round(3).tolist())
print(two_day["rain"].tolist(), two_day["temperature"].tolist())

sampler = DateIndexChainSampler(met.chain_record(features=()), SeasonWindow.none())
chain = sampler.block(int(met.calendar_ticks[0]), 6, 2, chain_generator(7, "met"))
print(chain.indices.tolist(), chain.draws_used)
print(met.gather(chain, ["rain"])["rain"].tolist())
```

```text
10 [1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
[nan, nan, 5.2, 17.9, nan, nan, 3.1, 3.5, 9.2, 8.8]
[17.9, nan, 3.5, 8.8] [10.375, 7.75, 10.625, 12.25]
[8, 9, 6, 7, 8, 9] 3
[0.0, 1.5, 0.4, 8.8, 0.0, 1.5]
```

The chain record's validity is the conjunction over every series, the antecedent total included, so the block
chain draws its two-day blocks only from runs of valid steps (here steps 6 to 9). 29 February is an ordinary
step.

## AORC-default chains for any basin

AORC covers 1979 to the present, hourly, at about 1 km, so any basin has a record with no
user-supplied data. Prepare the basin as for a fixed-basin scan, fetch the precipitation and
temperature tiles over its support, and extract the hourly series once:

<!-- snippet: skip reads the AORC archive over the network -->
```python
from stochastics.gridded import prepare_basin
from stochastics.gridded.basin_series import (
    extract_basin_series, plan_basin_series, read_basin_series, write_basin_series)
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import StoreFetcher

cache = ChunkCache("aorc-cache")
basin = prepare_basin("watershed.geojson", cache=cache,
                      subbasins={"Upper": "upper.geojson", "Lower": "lower.geojson"})
plan = plan_basin_series(basin, "1979-02-01T01", "2024-12-31T23", cache=cache)   # APCP and TMP tiles
StoreFetcher(cache).fetch(plan)                                                  # the only network step
series = extract_basin_series(basin, "1979-02-01T01", "2024-12-31T23", cache=cache)
write_basin_series(series, "basin-series")          # later: read_basin_series("basin-series")
```

The stores must be probed and their metadata cached first, as for a scan (`StoreFetcher.probe_stores`,
`ensure_metadata`). `plan_basin_series` lists only tiles touching positive basin support;
`extract_basin_series` reads the cache only. Temperature is the store's `TMP_2maboveground`, which
every store encodes like precipitation (int16 counts, scale 0.10000000149011612, no offset), in
kelvin; the series hold its area-weighted mean, precipitation its area-weighted mean depth.
Validity is kept per sub-basin as well as for the basin: an hour whose only missing cell lies in
`Lower` is invalid for the basin and for `Lower` but stays valid for `Upper`
(`series.subbasin_valid`); `series.basin_masked_subbasin_values("precipitation")` gives the sub-basin
series masked by the basin validity instead. A record built by `aorc_basin_record` carries the basin validity on its
two-dimensional `precipitation` and `temperature` series; a sub-basin's own validity reaches the record only
through `subbasin_series=True`, as the series `"<variable>:<sub-basin>"`.

Then build the record on the chain step and sample:

<!-- snippet: skip needs the basin series of the previous block -->
```python
from stochastics.chains import DateIndexChainSampler, SeasonWindow, chain_generator
from stochastics.records import aorc_basin_record, subdaily_indices

daily = aorc_basin_record(series, step_hours=24, units="si", antecedent_steps=(3,))
hourly = aorc_basin_record(series, step_hours=1)

sampler = DateIndexChainSampler(daily.chain_record(), SeasonWindow.day_of_year(15))
chain = sampler.knn(int(daily.calendar_ticks[0]), 45 * 365, chain_generator(master_seed, "met"))

days = daily.gather(chain)                                  # daily totals and means, every sub-basin
hours = hourly.gather(subdaily_indices(chain, daily, hourly), names=["precipitation", "temperature"])
```

The default kNN features are the basin-average precipitation and temperature (and the antecedent
totals asked for). `hours["precipitation"]` has one column per sub-basin and 24 rows per chain day:
whole AORC days are resampled, so the hourly pattern inside each day and the spatial pattern across
sub-basins are the ones that occurred together.

## Adding gauges

Gauge records enter through their readers and are merged with `align_records`, which intersects the
calendars and keeps each series' validity; the merged record's chain is valid only where every series
is, the common valid calendar.

<!-- snippet: skip needs NWIS and GHCN-Daily files downloaded for a study -->
```python
from stochastics.records import align_records, read_ghcn_daily, read_nwis_daily

inflow = read_nwis_daily("06752000_dv.rdb", units="si")            # local calendar days
station = read_ghcn_daily("USW00013904.dly", elements=["PRCP", "TMAX", "TMIN"])
aorc = aorc_basin_record(series, utc_offset_hours=-6)              # AORC on local standard days

record = align_records([aorc, inflow, station])
sampler = DateIndexChainSampler(record.chain_record(features=["aorc/basin_precipitation",
                                                             "aorc/basin_temperature"]),
                                SeasonWindow.day_of_year(15))
chain = sampler.knn(int(record.calendar_ticks[0]), 30 * 365, chain_generator(master_seed, "met"))
values = record.gather(chain)    # "aorc/precipitation", "usgs:06752000/discharge", "ghcn:.../prcp", ...
```

NWIS daily values and GHCN-Daily days are local calendar days. Shifting the AORC record by the site's
standard UTC offset before daily aggregation puts all three on local standard days;
`align_records` refuses a UTC record beside local ones unless `allow_mixed_time_basis=True`. Files are
read from disk; `fetch_nwis(site, start, end, path)` and `fetch_ghcn_daily(station, path)` download
them over HTTPS when wanted. Any other series, a model's own met or inflow record for example, enters
through `read_csv_record` with explicit units, step and time basis, or directly as a `RecordSeries`.

Records with different steps are aggregated to a common step first (`record.aggregate(24)`); instantaneous
streamflow is averaged into UTC steps by `read_nwis_instantaneous(path, step_hours=1)`.

## Refusals and limits

For a gathered inflow series, `stochastics.exports.dss.write_gage_series(variable="flow", ...)`
writes the same flow-gage records as `write_flow_series`. Supply the record's `cfs` or `m3/s` unit and
its actual interval. Use `data_type="PER-AVER"` for step means returned by record readers; use
`"INST-VAL"` for values at step starts. The former stamps the first value one interval after the
window start, while the latter stamps it at the start. Preserve the source time basis and select the
window explicitly; the writer does not shift or fill a series. See the
[flow clocks and shared-API example](../reference/exports-dss.md). Units are labeled, never converted.

- A record needs at least two steps and one valid step on a regular calendar: regrid a series onto the model step
  before building it, and leave gaps as invalid steps, never as missing ticks.
- A chain refuses a season pool with no admissible start or state; widen the window, shorten the block or
  lengthen the record. A seasonal stationary chain never wraps (`circular=True` needs `SeasonWindow.none()`).
- `align_records` refuses records of different steps or phases, calendars that do not overlap, and a UTC record
  beside local ones unless `allow_mixed_time_basis=True`.
- The full list of refusals is in the [chains](../reference/chains.md#refusals) and
  [record readers](../reference/records.md#refusals) references.
