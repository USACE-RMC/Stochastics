# stormhub DSS reference records

These files hold DSS grid records written by stormhub's own DSS writer, which
`tests/exports/test_dss.py` compares with `stochastics.exports.dss` record by record: pathnames,
every header field (grid type, data type, units, cell size, lower-left indices, SRS name and text,
null value, time-zone fields, statistics and range-limit table) and the binary32 cells bit for bit.

## Reference

- stormhub 0.5.0 at commit `6819c65` (the `lib/stormhub` submodule of storm-cloud-plugin `d754419`),
  `stormhub/met/zarr_to_dss.py`, function `noaa_zarr_to_dss`, called with the variable map that the
  storm-cloud `convert-to-dss` action passes (precipitation and temperature, one duration, 4-km
  output).
- The dependencies pinned by storm-cloud-plugin `d754419` (`constraints.txt`): hecdss 0.1.29,
  numpy 1.26.4, pandas 2.2.3, xarray 2024.11.0, rioxarray 0.18.1, rasterio 1.3.10 (GDAL 3.8.4,
  PROJ 9.3.1), dask 2025.1.0, zarr 2.18.3, on `python:3.12-slim` (CPython 3.12.15).

## Inputs

`make_inputs.py` writes `inputs.npz` (12 hourly stamps from 2015-12-31T19 of 40 by 50 AORC cells,
int16 counts of `APCP_surface` and `TMP_2maboveground` in the AORC v1.1 encoding) and
`domain.geojson` (the transposition domain). The counts include a corner never observed, a patch
missing at one stamp, and a stamp (2016-01-01T04) at which no precipitation cell holds data.

## Command

The reference image is built from `reference.Dockerfile` with a build context holding
storm-cloud-plugin's `constraints.txt` and a copy of its `lib/stormhub` directory
(`pyproject.toml` and the `stormhub` package):

```
docker build -t stormhub-dss-reference -f reference.Dockerfile <context>
docker run --rm -v <this directory>:/work -w /work stormhub-dss-reference python stormhub_reference.py
```

`stormhub_reference.py` writes the counts into a local Zarr store, replaces `open_aorc_zarr` with a
function that opens that store as stormhub opens the AORC bucket and declares `EPSG:4326`, and runs
`noaa_zarr_to_dss` unchanged for two windows of 6 hours:

| Storm | Window start | Outcome | Records |
|---|---|---|---|
| `storm-a` | 2015-12-31T20 | returned | 6 precipitation, then 6 temperature |
| `storm-b` | 2015-12-31T22 | raised `ValueError: cannot convert float NaN to integer` at the sixth precipitation grid, which holds no data | 5 precipitation, no temperature |

Per storm it keeps `<storm>.dss` (the file stormhub wrote), `<storm>-records.json` and
`<storm>-records.npz` (every record read back through hecdss 0.1.29), `<storm>-grids.npz` (the
binary64 grid handed to hecdss for each record, row 0 at the south edge, and for temperature the
same reprojection of the field in kelvin) and `<storm>-outcome.json`.

## File bytes are not deterministic

DSS files carry write times: writing `storm-a` a second time, two seconds later, gave a file with a
different SHA-256. The tests therefore compare records, never file bytes.
