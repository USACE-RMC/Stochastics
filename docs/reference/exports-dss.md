# stochastics.exports.dss

HEC-DSS precipitation, temperature and flow for HEC-HMS and the tools that read stormhub storms.

- **SHG storm grids.** One gridded record per hourly stamp on 4-km cells of the Standard Hydrologic
  Grid, written exactly as a stormhub 0.5.0 build writes them through the storm-cloud
  `convert-to-dss` action: precipitation (`PER-CUM`, `MM`) and then AORC 2-m air temperature
  (`INST-VAL`, `DEG C`), with stormhub's pathnames, header fields, header statistics and undefined
  cells. The records are tested bit for bit against records written by stormhub itself (the fixture
  README under `tests/exports/fixtures/dss/` names the reference commit and command).
- **Sub-basin gage series.** One regular time series per sub-basin for HEC-HMS precipitation gages
  (`PRECIP-INC`, `PER-CUM`) and temperature gages (`TEMPERATURE`, `INST-VAL`), written from arrays
  the caller supplies, for example transposed hyetographs.
- **Flow series.** One regular `FLOW` time series per location for HEC-HMS flow gages, the inflow
  of a source element: the scaled hydrograph of a volume-frequency event, or the flow of an inflow
  record a chain recipe gathers (see [Flow series](#flow-series) below).

The module formats records and converts units only. It never regrids: the SHG cells come from the
caller, normally from `stochastics.gridded.mirror.extract`, whose sampling map records stormhub's
nearest-neighbour reprojection. Temperature belongs to the same storm and placement as precipitation
and shares its window start and grid definition.

## Layouts

| Layout | Files | Holds |
|---|---|---|
| `storm-cloud` (default) | `<dir>/<YYYYMMDD>_<D>hr_st<k>_r<rank>.dss` | precipitation, then temperature |
| `flat` (contracts §11.1) | `<dir>/<YYYYMMDD>.dss` | precipitation, then temperature |
| `stormhub-tree` (contracts §11.1) | `<dir>/<rank>/<YYYYMMDD>.dss`, `<dir>/<rank>/<rank>.json` | precipitation, then temperature |

`stochastics.catalog.readers.read_stormhub_catalog` reads only the `PRECIPITATION` records of a
storm file, so every layout carries temperature and a `stormhub-tree` export reads back as its
precipitation.

The `stormhub-tree` item `<rank>.json` is the storm item of `stochastics.exports.stac`
(`storm_item_document`), standing alone without links: the window (`start_datetime`,
`end_datetime`, `datetime`), `aorc:statistics`, the Point geometry at the centroid, stormhub's
`AORC` asset, and the DSS file as an asset with its `file:checksum` (SHA-256 multihash) and
`file:size`, which tie the item to the file it describes. `aorc:transform`
(`transposition_shift`), `aorc:max_precip_location` (`max_precipitation_location`) and the bounds of
the valid transposition region as `bbox` (`item_bounds`; the point's bounds otherwise) are written
when given. `stochastics.exports.stac.write_storm_catalog` writes the catalog and collection around
such items.

## Grid inputs

`ShgGrids` holds the binary64 values that stormhub hands to `hecdss`: the decoded AORC value
`k * 0.10000000149011612` of the sampled source cell (millimetres, or kelvin for temperature) and NaN
where a cell has no data. `grids_from_extracted_storm` rebuilds them from a millimetre block of
`StormExtractor` when no observed cell is missing at any step. A grid without any data is refused:
stormhub's `hecdss` 0.1.29 cannot write it and the storm ends there, which is why a
`StormExtractor` block ends before its first such stamp.

`grids_from_extracted_temperature` takes a kelvin field of `TemperatureExtractor`, gathered through
the same sampling map and window start as the precipitation block, so the temperature transposes
with its storm. `export_storm` writes temperature for the precipitation block's steps only and
refuses, before writing anything, a storm whose temperature covers fewer steps or holds no data at
one of them. A storm extracted from the archive and exported in the `storm-cloud` layout equals
stormhub's own records bit for bit (`tests/exports/test_dss_temperature.py`).

An isopercentile-normalized storm (the normalization applied by this package rather than by HEC-HMS)
is written from the precipitation grids that `stochastics.normalization.normalized_shg_grids` scales
from these; temperature is never scaled. The writer itself does no scaling
([stochastics.normalization](normalization.md)).

## Flow series

`write_flow_series` writes the record an HEC-HMS flow gage names, one per location:
`/<A>/<location>/FLOW//<E>/<F>/` with units `CFS` or `M3/S` (the labels `cfs` and `m3/s`; nothing is
converted) and any DSS regular interval from one minute to one day (`flow_pathname` spells the E part
`30MIN`, `1HOUR` or `1DAY`, as HEC-HMS gage files do).

| Data type | Value `t` | Stamp | Use |
|---|---|---|---|
| `INST-VAL` (default) | the flow at the start of step `t` | `window_start + t * interval` | prepared hydrographs and volume-frequency events: HEC-HMS's own flow gages are `INST-VAL`, and a prepared step value is the flow at the step's start |
| `PER-AVER` | the mean flow over step `t` | `window_start + (t + 1) * interval` | records of step means, such as the readers of `stochastics.records` return |

`flow_stamps` gives the stamps and `flow_series_window` the window a gage variant and a control
specification name: the first to the last stamp for `INST-VAL`, the whole steps for `PER-AVER`.
`stochastics.exports.hms_gage` writes the gage file that names the records
([HEC-HMS text files](exports-hms.md)); the source element itself (`Flow Method: GAGE_FLOW`,
`Flow Gage: <name>`) belongs to the caller's basin model.

The records are tested against HEC-HMS 4.13's own: given the values of the three flow gages of its
routing verification project (hourly and 30-minute), the writer stores the same pathnames, DSS
blocks, data type, units, interval, times and every value bit for bit, and HEC's .NET `Hec.Dss` reads
those gages as `hecdss` does. In the same project HEC-HMS releases its source element's `INST-VAL`
gage value at each instant from the run start (`tests/exports/test_flow_gage.py`, fixtures in
`tests/exports/fixtures/hms-gage/`). HEC-HMS itself was not run on a file this module wrote.

::: stochastics.exports.dss

The shared gage API also accepts `variable="flow"`:

```python
from datetime import datetime
import numpy as np
from stochastics.exports.dss import write_gage_series

write_gage_series("inflow.dss", window_start=datetime(2020, 1, 1),
                  values=np.array([[1.0, 2.0, 1.5]]), locations=["Inflow"],
                  variable="flow", value_unit="cfs", data_type="INST-VAL")
```

This uses the same flow writer and clock table above: `INST-VAL` starts at the window start, while
`PER-AVER` starts one interval later. `m3/s` writes `M3/S`; values are never converted between flow units.
An explicit `output_unit` must match `CFS` or `M3/S` for the supplied input unit. `data_type=None` selects
the existing default. Precipitation and temperature keep their established end stamps and fixed types;
only a matching explicit type is accepted for those variables. The dedicated `write_flow_series` remains
supported. This example writes a new file; use `append=True` only when adding/replacing records is intended.

For precipitation and temperature, `gage_pathname` and `write_gage_series` take `interval_hours` as an integer or
a whole-valued float: `1.0` names the same record as `1`. A fractional, infinite or NaN interval is refused.
